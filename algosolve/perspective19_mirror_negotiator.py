"""
algosolve.perspective19_mirror_negotiator — Perspective19 ("Inside Man" / Mirror Negotiator)

Synthesizes the Nov–Dec 2026 Drive corpus (Active-Look antipodal mirroring, query duality,
backward fixed-point distillation) with filevisor (bounded observer sufficiency) and
structural-vision (two-timescale OnlineObserver, dual obstruction kernels, innovation-rank
refinement) into a C11+OpenMP dynamic frustration-mirror negotiator.

Rather than passively branching or applying static break weights, Perspective19 embeds a
two-timescale mirror inside the formula's own clause-variable tangle:
  - Fast state: instantaneous literal truth + weighted make/break gradient.
  - Slow mirror: smooth dynamic clause-frustration weights w[c] updated on local deadlocks
    so the formula's own refusals reshape the energy landscape from first principles.
  - When zero-energy consensus is reached: emits an independently verified SAT witness.
  - When a frustrated core persists (e.g., 3D Spin Glass or extremal Schur S(5)): returns
    the minimum-energy assignment plus the exact isolated tangle core for downstream
    meta-loop or boundary-lift handoff.
"""
from __future__ import annotations

import ctypes as _ct
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ._native import LIB as _LIB
from .perspectives import PerspectiveResult, _verify_cnf_model


def Perspective19(
    spec: Mapping[str, Any],
    *,
    max_flips: int = 6_000_000,
    seed: int = 42,
    n_threads: int = 0,
) -> PerspectiveResult:
    """Callable Strategy `Perspective19` — Mirror Negotiator ("Inside Man")."""
    t0 = time.perf_counter()
    domain = str(spec.get("type", "cnf")).lower()
    if domain == "ramsey":
        n_v = int(spec["n"])
        s_red = int(spec["s"])
        t_blue = int(spec["t"])
        blocks = int(spec.get("blocks", 0))
        apex = int(spec.get("apex", 0))
        init_adj = spec.get("init_red_adj")
        adj = np.zeros(n_v, dtype=np.uint64) if init_adj is None else np.asarray(init_adj, dtype=np.uint64)
        c_bc = _ct.c_int(0)
        ok_r = 0
        stage_a_cliques = None

        if blocks > 0 and (n_v - apex) % blocks == 0:
            m_blk = (n_v - apex) // blocks
            orbits: Dict[Any, List[Any]] = {}
            for u0 in range(n_v):
                for v0 in range(u0 + 1, n_v):
                    bu0 = u0 // m_blk if u0 < blocks * m_blk else blocks + (u0 - blocks * m_blk)
                    bv0 = v0 // m_blk if v0 < blocks * m_blk else blocks + (v0 - blocks * m_blk)
                    if bu0 < blocks and bv0 < blocks:
                        ru0, rv0 = u0 % m_blk, v0 % m_blk
                        key = ("intra", bu0, min((rv0 - ru0) % m_blk, (ru0 - rv0) % m_blk)) if bu0 == bv0 else ("cross", bu0, bv0, (rv0 - ru0) % m_blk)
                    else:
                        key = ("apex", bu0, bv0)
                    orbits.setdefault(key, []).append((u0, v0))
            orb_list = list(orbits.values())
            n_orb = len(orb_list)
            o_off = np.empty(n_orb + 1, dtype=np.int32); o_off[0] = 0
            ou_l: List[int] = []; ov_l: List[int] = []
            for oi, ed in enumerate(orb_list):
                for u0, v0 in ed:
                    ou_l.append(u0); ov_l.append(v0)
                o_off[oi + 1] = len(ou_l)
            ou_a = np.asarray(ou_l, dtype=np.int32)
            ov_a = np.asarray(ov_l, dtype=np.int32)
            ocol = np.zeros(n_orb, dtype=np.uint8)
            orb_steps = int(spec.get("orbit_steps", max(2000, min(20000, max_flips // 4))))
            ok_r = _LIB.algo_ramsey_orbit_mirror_omp(
                n_v, s_red, t_blue, n_orb,
                o_off.ctypes.data_as(_ct.POINTER(_ct.c_int)),
                ou_a.ctypes.data_as(_ct.POINTER(_ct.c_int)),
                ov_a.ctypes.data_as(_ct.POINTER(_ct.c_int)),
                orb_steps, int(seed), int(n_threads),
                ocol.ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                adj.ctypes.data_as(_ct.POINTER(_ct.c_uint64)),
                _ct.byref(c_bc),
            )
            stage_a_cliques = int(c_bc.value)
            if ok_r != 1:
                ok_r = _LIB.algo_ramsey_mirror_omp(
                    n_v, s_red, t_blue,
                    int(max_flips), int(seed + 101), int(n_threads),
                    1,
                    adj.ctypes.data_as(_ct.POINTER(_ct.c_uint64)),
                    _ct.byref(c_bc),
                )
        else:
            ok_r = _LIB.algo_ramsey_mirror_omp(
                n_v, s_red, t_blue,
                int(max_flips), int(seed), int(n_threads),
                1 if init_adj is not None else 0,
                adj.ctypes.data_as(_ct.POINTER(_ct.c_uint64)),
                _ct.byref(c_bc),
            )
        red_masks = [int(adj[u]) for u in range(n_v)]
        if ok_r == 1:
            # Exact independent Python bitmask verifier
            full_m = (1 << n_v) - 1
            R_m = [red_masks[u] & full_m & ~(1 << u) for u in range(n_v)]
            B_m = [(~R_m[u]) & full_m & ~(1 << u) for u in range(n_v)]
            def _has_k(adjs: List[int], k_sz: int) -> bool:
                def _dfs(msk: int, rem: int) -> bool:
                    if rem == 0:
                        return True
                    if msk.bit_count() < rem:
                        return False
                    while msk:
                        lsb = msk & -msk
                        w = lsb.bit_length() - 1
                        msk ^= lsb
                        if _dfs(msk & adjs[w], rem - 1):
                            return True
                    return False
                for u0 in range(n_v):
                    if _dfs(adjs[u0] & (~((1 << (u0 + 1)) - 1)), k_sz - 1):
                        return True
                return False
            ver_r = (not _has_k(R_m, s_red)) and (not _has_k(B_m, t_blue))
            return PerspectiveResult(
                perspective="Perspective19", domain="ramsey",
                status="SAT" if ver_r else "OBSTRUCTED",
                classification="RAMSEY_TABU_MIRROR_EXACT_SAT" if ver_r else "WITNESS_VERIFY_FAIL",
                resolved_stage="STAGE_1_RAMSEY_BITMASK_SAT",
                verified=ver_r, solution=red_masks if ver_r else None,
                metrics={
                    "n": n_v, "s": s_red, "t": t_blue, "min_mono_cliques": 0,
                    "stage_a_orbit_cliques": stage_a_cliques, "kernel": "algo_ramsey_orbit_mirror_omp+algo_ramsey_mirror_omp" if blocks > 0 else "algo_ramsey_mirror_omp",
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        return PerspectiveResult(
            perspective="Perspective19", domain="ramsey",
            status="NEAR_SAT_TANGLE_MAPPED",
            classification="RAMSEY_FRUSTRATED_TANGLE_MAPPED",
            resolved_stage="STAGE_2_RAMSEY_TANGLE_REPORT",
            verified=False, solution=red_masks,
            metrics={
                "n": n_v, "s": s_red, "t": t_blue, "min_mono_cliques": int(c_bc.value),
                "stage_a_orbit_cliques": stage_a_cliques, "kernel": "algo_ramsey_orbit_mirror_omp+algo_ramsey_mirror_omp" if blocks > 0 else "algo_ramsey_mirror_omp",
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if domain in ("hypergraph_kcolor", "kcolor", "csp_kcolor"):
        n_vars = int(spec["n_vars"])
        n_colors = int(spec["n_colors"])
        edges = [tuple(int(v) for v in e) for e in spec["edges"]]
        m_e = len(edges)
        e_off = np.empty(m_e + 1, dtype=np.int32)
        e_off[0] = 0
        e_flat: List[int] = []
        for ei, ed in enumerate(edges):
            e_flat.extend(ed)
            e_off[ei + 1] = len(e_flat)
        e_arr = np.asarray(e_flat, dtype=np.int32)
        cols = np.zeros(n_vars, dtype=np.uint8)
        c_bu = _ct.c_int(m_e)
        ok_k = _LIB.algo_csp_kempe_negotiator_omp(
            n_vars, n_colors, m_e,
            e_off.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            e_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            int(max_flips), int(seed), int(n_threads),
            cols.ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
            _ct.byref(c_bu),
        )
        coloring = [int(cols[v]) for v in range(n_vars)]
        if ok_k == 1:
            ver_k = all(len({coloring[v] for v in ed}) > 1 for ed in edges)
            return PerspectiveResult(
                perspective="Perspective19", domain=domain,
                status="SAT" if ver_k else "OBSTRUCTED",
                classification="MIRROR_KCOLOR_HYPERGRAPH_SAT" if ver_k else "WITNESS_VERIFY_FAIL",
                resolved_stage="STAGE_1_KCOLOR_MIRROR_EXACT_SAT",
                verified=ver_k, solution=coloring if ver_k else None,
                metrics={
                    "n_vars": n_vars, "n_colors": n_colors, "n_edges": m_e,
                    "best_mono_edges": 0, "kernel": "algo_csp_kempe_negotiator_omp",
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        return PerspectiveResult(
            perspective="Perspective19", domain=domain,
            status="NEAR_SAT_TANGLE_MAPPED",
            classification="KCOLOR_FRUSTRATED_TANGLE_MAPPED",
            resolved_stage="STAGE_2_KCOLOR_TANGLE_REPORT",
            verified=False, solution=coloring,
            metrics={
                "n_vars": n_vars, "n_colors": n_colors, "n_edges": m_e,
                "best_mono_edges": int(c_bu.value), "kernel": "algo_csp_kempe_negotiator_omp",
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if domain not in ("cnf", "sat"):
        return PerspectiveResult(
            perspective="Perspective19",
            domain=domain,
            status="UNSUPPORTED_DOMAIN",
            classification="DOMAIN_MISMATCH",
            resolved_stage="PREFLIGHT",
            verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    raw_clauses = [list(c) for c in spec["clauses"]]
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)
    m = len(raw_clauses)

    if m == 0:
        model = {v: False for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective19",
            domain="cnf",
            status="SAT",
            classification="TRIVIAL_EMPTY_CNF",
            resolved_stage="STAGE_0_PREFLIGHT",
            verified=True,
            solution=model,
            metrics={"n_vars": n_vars, "n_clauses": 0, "best_unsat": 0},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    offsets = np.empty(m + 1, dtype=np.int32)
    offsets[0] = 0
    flat_lits: List[int] = []
    for ci, cl in enumerate(raw_clauses):
        flat_lits.extend(int(l) for l in cl)
        offsets[ci + 1] = len(flat_lits)
    lits_arr = np.asarray(flat_lits, dtype=np.int32)

    asg = np.zeros(n_vars, dtype=np.uint8)
    best_u = _ct.c_int(m)

    ok = _LIB.algo_mirror_negotiator_omp(
        n_vars,
        m,
        offsets.ctypes.data_as(_ct.POINTER(_ct.c_int)),
        lits_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
        int(max_flips),
        int(seed),
        int(n_threads),
        asg.ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
        _ct.byref(best_u),
    )

    model = {v + 1: bool(asg[v]) for v in range(n_vars)}
    if ok == 1:
        ver = _verify_cnf_model(raw_clauses, model)
        return PerspectiveResult(
            perspective="Perspective19",
            domain="cnf",
            status="SAT" if ver else "OBSTRUCTED",
            classification="MIRROR_NEGOTIATOR_EXACT_SAT" if ver else "WITNESS_VERIFY_FAIL",
            resolved_stage="STAGE_1_MIRROR_NEGOTIATOR_EXACT_SAT",
            verified=ver,
            solution=model if ver else None,
            metrics={
                "n_vars": n_vars,
                "n_clauses": m,
                "best_unsat": 0,
                "satisfaction_ratio": 1.0,
                "kernel": "algo_mirror_negotiator_omp",
            },
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 2 (v6.1): Collective Droplet / Ejection-Chain Mirror (x -> x ^ 1_D)
    droplets_committed = 0
    if ok != 1:
        c_drop_u = _ct.c_int(best_u.value)
        c_drop_comm = _ct.c_int(0)
        ok_d = _LIB.algo_droplet_negotiator_c11(
            n_vars,
            m,
            offsets.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            lits_arr.ctypes.data_as(_ct.POINTER(_ct.c_int)),
            15000,
            128,
            int(seed + 101),
            asg.ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
            _ct.byref(c_drop_u),
            _ct.byref(c_drop_comm),
        )
        droplets_committed = int(c_drop_comm.value)
        model = {v + 1: bool(asg[v]) for v in range(n_vars)}
        if ok_d == 1:
            ver = _verify_cnf_model(raw_clauses, model)
            return PerspectiveResult(
                perspective="Perspective19",
                domain="cnf",
                status="SAT" if ver else "OBSTRUCTED",
                classification="MIRROR_DROPLET_COLLECTIVE_SAT" if ver else "WITNESS_VERIFY_FAIL",
                resolved_stage="STAGE_2_COLLECTIVE_DROPLET_SAT",
                verified=ver,
                solution=model if ver else None,
                metrics={
                    "n_vars": n_vars,
                    "n_clauses": m,
                    "best_unsat": 0,
                    "satisfaction_ratio": 1.0,
                    "droplets_committed": droplets_committed,
                    "kernel": "algo_mirror_negotiator_omp+algo_droplet_negotiator_c11",
                },
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # Isolate the exact frustrated tangle core from the lowest-energy mirror state
    unsat_indices: List[int] = []
    tangle_vars = set()
    for ci, cl in enumerate(raw_clauses):
        if not any((model[abs(l)] if l > 0 else not model[abs(l)]) for l in cl):
            unsat_indices.append(ci)
            for l in cl:
                tangle_vars.add(abs(l))

    sat_ratio = round(1.0 - len(unsat_indices) / max(1, m), 6)
    return PerspectiveResult(
        perspective="Perspective19",
        domain="cnf",
        status="NEAR_SAT_TANGLE_MAPPED",
        classification="FRUSTRATED_TANGLE_CORE_ISOLATED",
        resolved_stage="STAGE_2_TANGLE_CORE_REPORT",
        verified=False,
        solution=model,
        metrics={
            "n_vars": n_vars,
            "n_clauses": m,
            "best_unsat": len(unsat_indices),
            "satisfaction_ratio": sat_ratio,
            "tangle_core_size": len(tangle_vars),
            "droplets_committed": droplets_committed,
            "tangle_clause_indices": unsat_indices[:32],
            "kernel": "algo_mirror_negotiator_omp",
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


MirrorNegotiatorPerspective = Perspective19
mirror_negotiator_perspective = Perspective19


def ramsey_local_tangle_cdcl_reglue(
    n: int,
    red_masks: Sequence[int],
    s: int,
    t: int,
    window_verts: Sequence[int],
) -> Dict[str, Any]:
    """Exact Mirror -> CDCL Local Tangle-Core Re-Gluer (v6.6).
    Freezes all exterior edges outside `window_verts`, encodes every forbidden Red s-clique
    and Blue t-clique intersecting the window as exact CNF clauses over the local free edges,
    and invokes C11 Hybrid CDCL (`solve_cnf_hybrid`) to either synthesize a verified multi-edge
    re-gluing (SAT) or certify an exact local obstruction proof (UNSAT)."""
    from itertools import combinations
    from .sat import solve_cnf_hybrid

    W = sorted(set(int(v) for v in window_verts))
    full = (1 << n) - 1
    R = [int(red_masks[u]) & full & ~(1 << u) for u in range(n)]
    B = [(~R[u]) & full & ~(1 << u) for u in range(n)]

    e2var: Dict[Any, int] = {}
    vid = 1
    for i in range(len(W)):
        for j in range(i + 1, len(W)):
            e2var[(W[i], W[j])] = vid
            vid += 1
    n_free = vid - 1

    clauses: List[List[int]] = []
    w_mask = 0
    for w in W:
        w_mask |= (1 << w)
    ext_mask = full ^ w_mask

    for color, k, adj in ((1, s, R), (0, t, B)):
        def _gen(rem_ext: int, cand_ext: int, common_w: int, cur_ext_size: int) -> None:
            need_w = k - cur_ext_size
            if need_w <= len(W) and common_w.bit_count() >= need_w:
                if rem_ext == 0:
                    cw_list = [w for w in W if (common_w >> w) & 1]
                    for comb in combinations(cw_list, need_w):
                        cl = []
                        for a in range(len(comb)):
                            for b in range(a + 1, len(comb)):
                                v_id = e2var[(comb[a], comb[b])]
                                cl.append(-v_id if color == 1 else v_id)
                        clauses.append(cl)
                    return
            if rem_ext == 0:
                return
            m_cur = cand_ext
            while m_cur:
                lsb = m_cur & -m_cur
                u = lsb.bit_length() - 1
                m_cur ^= lsb
                ncw = common_w & adj[u]
                if ncw.bit_count() >= k - (cur_ext_size + 1) - (rem_ext - 1):
                    _gen(rem_ext - 1, m_cur & adj[u], ncw, cur_ext_size + 1)

        for r_ext in range(0, k - 1):
            _gen(r_ext, ext_mask, w_mask, 0)

    t0 = time.perf_counter()
    res = solve_cnf_hybrid(n_free, clauses)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)

    new_masks = None
    if res.get("status") == "SAT":
        asg = res.get("assignment") or res.get("model")
        if isinstance(asg, list):
            asg_map = {i + 1: bool(asg[i]) for i in range(len(asg))}
        else:
            asg_map = dict(asg or {})
        new_R = list(R)
        for (u, v), v_id in e2var.items():
            if asg_map.get(v_id, False):
                new_R[u] |= (1 << v); new_R[v] |= (1 << u)
            else:
                new_R[u] &= ~(1 << v); new_R[v] &= ~(1 << u)
        new_masks = new_R

    return {
        "status": res.get("status"),
        "window_size": len(W),
        "free_edges": n_free,
        "exact_clauses": len(clauses),
        "conflicts": res.get("conflicts", 0),
        "elapsed_ms": ms,
        "reglued_red_masks": new_masks,
    }
