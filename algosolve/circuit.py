"""Exact Clifford+T Quantum Circuit Amplitude Engine (Moving-Frame + Matroid-Width DAG + Bit-Slicing)."""
from __future__ import annotations

import ctypes
import time
from typing import Any, Sequence

import numpy as np

from ._native import LIB
from .gf2 import gf2_rank


def _conj_pauli_backward(x: int, z: int, sign: int, g: tuple[Any, ...]) -> tuple[int, int, int]:
    op = g[0]
    if op == "X":
        if (z >> g[1]) & 1: sign ^= 1
    elif op == "Z":
        if (x >> g[1]) & 1: sign ^= 1
    elif op == "H":
        q = g[1]; b = 1 << q
        xq, zq = (x >> q) & 1, (z >> q) & 1
        if xq != zq: x ^= b; z ^= b
        elif xq & zq: sign ^= 1
    elif op == "S":
        q = g[1]; b = 1 << q
        if x & b:
            if not (z & b): sign ^= 1
            z ^= b
    elif op == "Sdg":
        q = g[1]; b = 1 << q
        if x & b:
            if z & b: sign ^= 1
            z ^= b
    elif op == "CNOT":
        c_q, t_q = g[1], g[2]
        xc, zc, xt, zt = (x >> c_q) & 1, (z >> c_q) & 1, (x >> t_q) & 1, (z >> t_q) & 1
        if xc & zt & (xt ^ zc ^ 1): sign ^= 1
        if xc: x ^= (1 << t_q)
        if zt: z ^= (1 << c_q)
    elif op == "CZ":
        a_q, b_q = g[1], g[2]
        xa, za, xb, zb = (x >> a_q) & 1, (z >> a_q) & 1, (x >> b_q) & 1, (z >> b_q) & 1
        if xa & xb & (za ^ zb): sign ^= 1
        if xa: z ^= (1 << b_q)
        if xb: z ^= (1 << a_q)
    return x, z, sign


def _add_basis(v: int, piv: dict[int, int]) -> bool:
    x = v
    while x:
        b = x.bit_length() - 1
        if b in piv: x ^= piv[b]
        else: piv[b] = x; return True
    return False


def _in_basis(v: int, piv: dict[int, int]) -> bool:
    x = v
    while x:
        b = x.bit_length() - 1
        if b in piv: x ^= piv[b]
        else: return False
    return True


def matroid_width_profile(rotations: Sequence[list[int]]) -> tuple[int, list[int]]:
    m = len(rotations)
    if m == 0:
        return 0, [0]
    pref = [0] * (m + 1); piv: dict[int, int] = {}
    for j in range(m):
        if rotations[j][0]: _add_basis(rotations[j][0], piv)
        pref[j + 1] = len(piv)
    tot = pref[m]
    suff = [0] * (m + 1); piv_s: dict[int, int] = {}
    for j in range(m - 1, -1, -1):
        if rotations[j][0]: _add_basis(rotations[j][0], piv_s)
        suff[j] = len(piv_s)
    widths = [pref[j] + suff[j] - tot for j in range(m + 1)]
    return max(widths), widths


def compile_moving_frame(gates: Sequence[tuple[Any, ...]]) -> dict[str, Any]:
    """Pull all T/Tdg rotations into the initial Clifford frame, fuse, strip pure-Z, and min-width schedule."""
    t0 = time.perf_counter()
    cliffords: list[tuple[Any, ...]] = []
    rots: list[list[int]] = []
    for g in gates:
        if g[0] in ("T", "Tdg"):
            x, z, s = 0, 1 << g[1], 0
            for cg in reversed(cliffords):
                x, z, s = _conj_pauli_backward(x, z, s, cg)
            k = 1 if g[0] == "T" else 7
            if s: k = (-k) % 8
            rots.append([x, z, k])
        else:
            cliffords.append(g)
    raw_t = len(rots)

    def commutes(r1: list[int], r2: list[int]) -> bool:
        return (((r1[0] & r2[1]).bit_count() ^ (r1[1] & r2[0]).bit_count()) & 1) == 0

    # Fuse commuting identical axes
    fused = True
    while fused:
        fused = False
        i = 0
        while i < len(rots):
            if rots[i][2] == 0:
                rots.pop(i); fused = True; continue
            j = i + 1
            while j < len(rots):
                if rots[j][0] == rots[i][0] and rots[j][1] == rots[i][1]:
                    if all(commutes(rots[j], rots[m]) for m in range(i + 1, j)):
                        rots[i][2] = (rots[i][2] + rots[j][2]) % 8
                        rots.pop(j); fused = True; break
                j += 1
            i += 1

    # Strip leading pure-Z global phases
    changed = True
    while changed:
        changed = False
        for i in range(len(rots)):
            if rots[i][0] == 0 and all(commutes(rots[i], rots[m]) for m in range(i)):
                rots.pop(i); changed = True; break

    raw_w, _ = matroid_width_profile(rots)

    # Commutation-DAG min-width topological ordering
    m = len(rots)
    adj: list[list[int]] = [[] for _ in range(m)]
    indeg = [0] * m
    for a in range(m):
        for b in range(a + 1, m):
            if not commutes(rots[a], rots[b]):
                adj[a].append(b); indeg[b] += 1

    avail = [i for i in range(m) if indeg[i] == 0]
    rem = set(range(m))
    ordered: list[list[int]] = []
    pref_piv: dict[int, int] = {}
    while avail:
        best_idx = 0
        best_key = (10**9, 10**9, 10**9)
        for idx, node in enumerate(avail):
            ux = rots[node][0]
            if ux == 0:
                key = (-1, 0, node)
            else:
                in_p = _in_basis(ux, pref_piv)
                f_dim = gf2_rank([rots[r][0] for r in rem if r != node and rots[r][0]])
                p_dim = len(pref_piv) + (0 if in_p else 1)
                key = (p_dim + f_dim, 0 if in_p else 1, node)
            if key < best_key:
                best_key = key; best_idx = idx
        chosen = avail.pop(best_idx)
        rem.remove(chosen)
        ordered.append(rots[chosen])
        if rots[chosen][0]: _add_basis(rots[chosen][0], pref_piv)
        for nxt in adj[chosen]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0: avail.append(nxt)

    opt_w, _ = matroid_width_profile(ordered)
    return {
        "raw_t": raw_t,
        "fused_t": len(ordered),
        "raw_width": raw_w,
        "opt_width": opt_w,
        "rotations": ordered,
        "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def eval_circuit_amplitude(
    gates: Sequence[tuple[Any, ...]],
    target_y: int = 0,
    *,
    max_width: int = 25,
    auto_slice_cap: int = 6,
) -> dict[str, Any]:
    """
    Evaluate exact moving-frame amplitude <target_y | phi> and probability |<target_y | phi>|^2
    for a Clifford+T circuit (n <= 64), automatically bit-slicing bottleneck rotations if opt_width > max_width.
    """
    t0 = time.perf_counter()
    mf = compile_moving_frame(gates)
    rots = mf["rotations"]
    m = len(rots)

    # Auto-select bottleneck slice rotations if opt_width exceeds max_width
    slice_idxs: list[int] = []
    if mf["opt_width"] > max_width:
        active = list(range(m))
        cur_w = mf["opt_width"]
        while cur_w > max_width and len(slice_idxs) < auto_slice_cap:
            best_r, best_w = None, 10**9
            for r in active:
                test_r = [rots[i] if (i in active and i != r) else [0, 0, 0] for i in range(m)]
                wt, _ = matroid_width_profile(test_r)
                if wt < best_w:
                    best_w, best_r = wt, r
            if best_r is None:
                break
            if best_w >= cur_w:
                # Multiplicity > 1 plateau: pick a rotation touching the peak cut so subsequent slices drop width!
                _, widths_now = matroid_width_profile([rots[i] if i in active else [0, 0, 0] for i in range(m)])
                peak_j = widths_now.index(cur_w)
                best_r = min(active, key=lambda r: abs(r - peak_j))
            slice_idxs.append(best_r)
            active.remove(best_r)
            cur_w = best_w

    ux = np.array([r[0] for r in rots], dtype=np.uint64)
    wz = np.array([r[1] for r in rots], dtype=np.uint64)
    ks = np.array([r[2] for r in rots], dtype=np.int32)
    si = np.array(slice_idxs, dtype=np.int32)
    ore, oim = ctypes.c_double(0.0), ctypes.c_double(0.0)
    pw, pr = ctypes.c_int(0), ctypes.c_int(0)

    rc = LIB.algo_eval_mf_amplitude(
        m,
        ux.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if m else None,
        wz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if m else None,
        ks.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if m else None,
        len(slice_idxs),
        si.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if slice_idxs else None,
        ctypes.c_uint64(target_y),
        max_width,
        ctypes.byref(ore), ctypes.byref(oim), ctypes.byref(pw), ctypes.byref(pr),
    )
    amp = complex(ore.value, oim.value)
    return {
        "status": "EXACT" if rc == 0 else ("WIDTH_CAP_EXCEEDED" if rc == -1 else "ERROR"),
        "amplitude": amp,
        "probability": abs(amp) ** 2,
        "raw_t": mf["raw_t"],
        "fused_t": mf["fused_t"],
        "raw_width": mf["raw_width"],
        "opt_width": mf["opt_width"],
        "slices": len(slice_idxs),
        "peak_width": pw.value,
        "pruned_zero_cubes": pr.value,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def compress_circuit_adjoint(
    gates: Sequence[tuple[Any, ...]],
    n_qubits: int | None = None,
    *,
    max_paulis: int = 4,
    max_depth: int = 10,
    max_nodes: int = 25_000,
    require_width_nonincreasing: bool = True,
) -> dict[str, Any]:
    """Adjoint-Koopman Moving-Frame Matroid-Width Compressor.

    Synthesizes a provably shortest entangling Clifford frame prefix C* via
    `algosolve.koopman.navigate_adjoint` that rotates the leading commuting
    non-diagonal Pauli T-rotations into pure-Z, stripping them from the moving
    frame and collapsing `raw_width` and `opt_width`.
    """
    from .koopman import build_koopman_closure

    t0 = time.perf_counter()
    mf_before = compile_moving_frame(gates)
    rots = mf_before["rotations"]

    if n_qubits is None:
        max_q = 0
        for g in gates:
            for arg in g[1:]:
                if isinstance(arg, int) and arg > max_q:
                    max_q = arg
        n_qubits = max_q + 1

    def commutes(r1: list[int], r2: list[int]) -> bool:
        return (((r1[0] & r2[1]).bit_count() ^ (r1[1] & r2[0]).bit_count()) & 1) == 0

    # Select up to `k_cap` leading mutually commuting non-diagonal rotations (x != 0)
    k_cap = min(max_paulis, max(1, 32 // max(1, n_qubits)))
    chosen: list[list[int]] = []
    for i, r in enumerate(rots):
        if r[0] == 0:
            continue
        # Must commute with all earlier unchosen rotations so it can be stripped at the front
        if not all(commutes(r, rots[j]) for j in range(i)):
            continue
        if all(commutes(r, c) for c in chosen):
            # Avoid duplicate (x, z) axes
            if not any(r[0] == c[0] and r[1] == c[1] for c in chosen):
                chosen.append(r)
                if len(chosen) >= k_cap:
                    break

    if not chosen or 2 * n_qubits * len(chosen) > 64:
        return {
            "compressed": False,
            "reason": "no_eligible_leading_paulis",
            "clifford_prefix": [],
            "compressed_gates": list(gates),
            "before": {k: mf_before[k] for k in ("fused_t", "raw_width", "opt_width")},
            "after": {k: mf_before[k] for k in ("fused_t", "raw_width", "opt_width")},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    k = len(chosen)
    nv = 2 * n_qubits * k

    # Build backward symplectic Clifford generators {H_q, S_q, CNOT_{q, q+1}} replicated across k Paulis
    # Bit layout for Pauli p (0..k-1): x_q at p*2n + q, z_q at p*2n + n + q
    actions: dict[str, list[list[int]]] = {}
    gate_map: dict[str, tuple[Any, ...]] = {}

    def make_action(g: tuple[Any, ...]) -> list[list[int]]:
        coords = [[1 << b] for b in range(nv)]
        op = g[0]
        for p in range(k):
            xb = p * 2 * n_qubits
            zb = xb + n_qubits
            if op == "H":
                q = g[1]
                coords[xb + q] = [1 << (zb + q)]
                coords[zb + q] = [1 << (xb + q)]
            elif op == "S":
                q = g[1]
                coords[zb + q] = [1 << (zb + q), 1 << (xb + q)]
            elif op == "CNOT":
                c, t = g[1], g[2]
                coords[xb + t] = [1 << (xb + t), 1 << (xb + c)]
                coords[zb + c] = [1 << (zb + c), 1 << (zb + t)]
        return coords

    for q in range(n_qubits):
        for name, g in [(f"H_{q}", ("H", q)), (f"S_{q}", ("S", q))]:
            actions[name] = make_action(g)
            gate_map[name] = g
    for q in range(n_qubits - 1):
        name = f"CNOT_{q}_{q+1}"
        g = ("CNOT", q, q + 1)
        actions[name] = make_action(g)
        gate_map[name] = g

    # Observe all X bits across all k Paulis; target is x = 0 (pure Z!)
    observables = {}
    target_obs = {}
    for p in range(k):
        xb = p * 2 * n_qubits
        for q in range(n_qubits):
            oname = f"x_{p}_{q}"
            observables[oname] = [1 << (xb + q)]
            target_obs[oname] = 0

    state0 = 0
    for p, r in enumerate(chosen):
        xb = p * 2 * n_qubits
        zb = xb + n_qubits
        for q in range(n_qubits):
            if (r[0] >> q) & 1:
                state0 |= (1 << (xb + q))
            if (r[1] >> q) & 1:
                state0 |= (1 << (zb + q))

    km = build_koopman_closure(nv, actions, observables, max_dim=64)
    nav = km.navigate_adjoint(state0, target_obs, max_depth=max_depth, max_fwd_states=max_nodes, max_bwd_ops=max_nodes)

    if not nav.found:
        return {
            "compressed": False,
            "reason": nav.status,
            "clifford_prefix": [],
            "compressed_gates": list(gates),
            "before": {key: mf_before[key] for key in ("fused_t", "raw_width", "opt_width")},
            "after": {key: mf_before[key] for key in ("fused_t", "raw_width", "opt_width")},
            "visited_states": nav.visited_states,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # In compile_moving_frame, prepending prefix C* conjugates every Pauli backward through reversed(C*).
    # Because nav.actions applies backward steps [g_0, g_1, ..., g_{L-1}] in order,
    # reversed(C*) must equal [g_0, ..., g_{L-1}] => C* = [g_{L-1}, ..., g_0]!
    prefix = [gate_map[name] for name in reversed(nav.actions)]
    compressed_gates = prefix + list(gates)
    mf_after = compile_moving_frame(compressed_gates)

    width_ok = (mf_after["opt_width"] <= mf_before["opt_width"]) if require_width_nonincreasing else True
    improved = width_ok and (mf_after["opt_width"] < mf_before["opt_width"] or mf_after["fused_t"] < mf_before["fused_t"])
    if not improved:
        return {
            "compressed": False,
            "reason": "width_regression_rejected" if not width_ok else "no_improvement",
            "paulis_targeted": k,
            "clifford_prefix": [],
            "compressed_gates": list(gates),
            "before": {key: mf_before[key] for key in ("fused_t", "raw_width", "opt_width")},
            "after": {key: mf_before[key] for key in ("fused_t", "raw_width", "opt_width")},
            "delta_opt_width": 0,
            "delta_fused_t": 0,
            "visited_states": nav.visited_states,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "compressed": True,
        "paulis_targeted": k,
        "clifford_prefix": prefix,
        "compressed_gates": compressed_gates,
        "before": {key: mf_before[key] for key in ("fused_t", "raw_width", "opt_width")},
        "after": {key: mf_after[key] for key in ("fused_t", "raw_width", "opt_width")},
        "delta_opt_width": mf_before["opt_width"] - mf_after["opt_width"],
        "delta_fused_t": mf_before["fused_t"] - mf_after["fused_t"],
        "visited_states": nav.visited_states,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
