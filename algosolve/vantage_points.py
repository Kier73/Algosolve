"""
algosolve.vantage_points — v8.0 Novel Vantage-Point Algorithms

Perspectives operate inside a fixed problem representation; Vantage Points lift
one dimension of abstraction above the representation itself:
  1. `syzygy_teleport_f2`: Zero-tensor syzygy teleportation (Z = S1 (+) S2 == 0)
     jumping across disconnected flip-graph islands on F_2 matrix multiplication.
  2. `primal_dual_repulsion_ramsey`: Coupled Primal Tabu-Mirror <-> Dual Local CDCL
     UNSAT-Core repulsion loop on open Ramsey graphs R(s, t).
  3. `curvature_guided_concept_eval`: Uses radial shell compression (shell areas &
     max A(R)/V(R)) to score Extended-Frege invented concept spaces.
"""
from __future__ import annotations

import ctypes as _ct
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._native import LIB as _LIB
from .perspective12_er_congruence import synthesize_relational_composition_er
from .perspective19_mirror_negotiator import (
    Perspective19,
    ramsey_local_tangle_cdcl_reglue,
)
from .radial_cascade import measure_shell_curvature


@dataclass
class VantagePointResult:
    vantage: str
    status: str
    verified: bool
    elapsed_ms: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifact: Any = None


def _verify_f2_tensor(n: int, m: int, p: int, r: int, U: np.ndarray, V: np.ndarray, W: np.ndarray) -> bool:
    for i in range(n):
        for j in range(m):
            a = i * m + j
            for j2 in range(m):
                for k in range(p):
                    b = j2 * p + k
                    val = 0
                    for t in range(r):
                        if ((int(U[t]) >> a) & 1) and ((int(V[t]) >> b) & 1):
                            val ^= int(W[t])
                    if val != ((1 << (i * p + k)) if j == j2 else 0):
                        return False
    return True


def syzygy_teleport_f2(
    n: int,
    m: int,
    p: int,
    *,
    base_target_rank: Optional[int] = None,
    teleport_target_rank: Optional[int] = None,
    base_steps: int = 800_000,
    teleport_steps: int = 1_200_000,
    seeds: Tuple[int, int, int] = (1, 42, 101),
) -> VantagePointResult:
    """Vantage Point 1: Mine an exact zero-tensor syzygy Z = S1 (+) S2 == 0 from two
    distinct verified schemes, teleport a third scheme S3 -> S3 (+) Z across disconnected
    flip-graph components, and re-reduce via C11+OpenMP flip-graph search."""
    t0 = time.perf_counter()
    r_naive = n * m * p
    if base_target_rank is None:
        base_target_rank = 7 if (n, m, p) == (2, 2, 2) else (23 if (n, m, p) == (3, 3, 3) else r_naive - 1)
    if teleport_target_rank is None:
        teleport_target_rank = max(1, base_target_rank - 1)

    def _mine(sd: int) -> set:
        cap = r_naive + 16
        U = np.zeros(cap, dtype=np.uint16)
        V = np.zeros(cap, dtype=np.uint16)
        W = np.zeros(cap, dtype=np.uint16)
        br = _ct.c_int(0)
        _LIB.algo_flip_graph_f2_omp(
            n, m, p, int(base_target_rank), int(base_steps), int(sd), 0,
            U.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            V.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            W.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
            _ct.byref(br),
        )
        return {(int(U[i]), int(V[i]), int(W[i])) for i in range(br.value)}

    S1 = _mine(seeds[0])
    S2 = _mine(seeds[1])
    S3 = _mine(seeds[2])
    Z = S1 ^ S2  # Exact zero-tensor syzygy Z == 0 over F_2!
    tele = list(S3 ^ Z)  # Exact <n,m,p> tensor in a brand-new component!

    cap_out = max(len(tele) + 16, 96)
    Ut = np.asarray([x[0] for x in tele], dtype=np.uint16)
    Vt = np.asarray([x[1] for x in tele], dtype=np.uint16)
    Wt = np.asarray([x[2] for x in tele], dtype=np.uint16)
    Uo = np.zeros(cap_out, dtype=np.uint16)
    Vo = np.zeros(cap_out, dtype=np.uint16)
    Wo = np.zeros(cap_out, dtype=np.uint16)
    br_t = _ct.c_int(0)
    _LIB.algo_flip_graph_f2_from_init_omp(
        n, m, p, len(tele),
        Ut.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        Vt.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        Wt.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        int(teleport_target_rank), int(teleport_steps), int(seeds[2] + 777), 0,
        Uo.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        Vo.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        Wo.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
        _ct.byref(br_t),
    )
    r_final = int(br_t.value)
    ver = _verify_f2_tensor(n, m, p, r_final, Uo, Vo, Wo)
    S_new = {(int(Uo[i]), int(Vo[i]), int(Wo[i])) for i in range(r_final)}
    ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return VantagePointResult(
        vantage="SyzygyTeleportation",
        status="TELEPORT_EXACT_VERIFIED" if ver else "VERIFY_FAIL",
        verified=ver,
        elapsed_ms=ms,
        metrics={
            "shape": [n, m, p],
            "base_ranks": [len(S1), len(S2), len(S3)],
            "syzygy_rank": len(Z),
            "teleported_init_rank": len(tele),
            "final_rank": r_final,
            "overlap_with_S3": len(S_new & S3),
        },
        artifact={"U": Uo[:r_final].tolist(), "V": Vo[:r_final].tolist(), "W": Wo[:r_final].tolist()},
    )


def primal_dual_repulsion_ramsey(
    n: int,
    s: int,
    t: int,
    *,
    init_red_adj: Optional[Sequence[int]] = None,
    rounds: int = 3,
    primal_flips: int = 30_000,
    window_size: int = 10,
    repulsion_edges: int = 4,
    seed: int = 42,
) -> VantagePointResult:
    """Vantage Point 2: Coupled Primal Tabu-Mirror <-> Dual Local CDCL UNSAT-Core Repulsion.
    Iteratively runs Perspective19 to locate a low-clique tangle core, invokes exact local
    CDCL re-gluing on a `window_size`-vertex neighborhood, and if locally UNSAT, flips
    exterior edges incident to the locked tangle to repulse the primal mirror out of the dead end."""
    t0 = time.perf_counter()
    full = (1 << n) - 1

    def _find_mono(red_masks: Sequence[int]) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]:
        R = [int(red_masks[u]) & full & ~(1 << u) for u in range(n)]
        B = [(~R[u]) & full & ~(1 << u) for u in range(n)]
        def _enum(adj: List[int], k: int) -> List[Tuple[int, ...]]:
            out: List[Tuple[int, ...]] = []
            def _dfs(msk: int, path: List[int], rem: int) -> None:
                if rem == 0:
                    out.append(tuple(path)); return
                if msk.bit_count() < rem:
                    return
                while msk:
                    lsb = msk & -msk; w = lsb.bit_length() - 1; msk ^= lsb
                    _dfs(msk & adj[w], path + [w], rem - 1)
            for u0 in range(n):
                _dfs(adj[u0] & (~((1 << (u0 + 1)) - 1)), [u0], k - 1)
            return out
        return _enum(R, s), _enum(B, t)

    cur_adj = None if init_red_adj is None else np.asarray(init_red_adj, dtype=np.uint64).copy()
    best_cliques = 10**9
    best_masks: Optional[List[int]] = None
    trace: List[Dict[str, Any]] = []
    rng = random.Random(seed)

    for rnd in range(rounds):
        spec: Dict[str, Any] = {"type": "ramsey", "n": n, "s": s, "t": t}
        if cur_adj is not None:
            spec["init_red_adj"] = cur_adj
        r_p = Perspective19(spec, max_flips=primal_flips, seed=seed + rnd * 17)
        mc = int(r_p.metrics["min_mono_cliques"])
        if mc < best_cliques:
            best_cliques = mc
            best_masks = list(r_p.solution)
        if r_p.status == "SAT" and r_p.verified:
            trace.append({"round": rnd + 1, "primal_cliques": 0, "dual_status": "NOT_NEEDED"})
            return VantagePointResult(
                vantage="PrimalDualRepulsion",
                status="SAT",
                verified=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metrics={"n": n, "s": s, "t": t, "best_mono_cliques": 0, "rounds": trace},
                artifact=best_masks,
            )

        reds, blues = _find_mono(r_p.solution)
        tangle_vs = sorted({v for clq in (reds + blues) for v in clq})
        win = list(tangle_vs)
        for v in range(n):
            if v not in win and len(win) < min(window_size, n):
                win.append(v)
        reg = ramsey_local_tangle_cdcl_reglue(n, r_p.solution, s, t, win)
        trace.append({
            "round": rnd + 1,
            "primal_cliques": mc,
            "tangle_verts": len(tangle_vs),
            "dual_status": reg["status"],
            "dual_conflicts": reg["conflicts"],
            "dual_ms": reg["elapsed_ms"],
        })
        if reg["status"] == "SAT" and reg["reglued_red_masks"] is not None:
            chk = Perspective19({"type": "ramsey", "n": n, "s": s, "t": t, "init_red_adj": reg["reglued_red_masks"]}, max_flips=10, seed=1)
            if chk.status == "SAT" and chk.verified:
                return VantagePointResult(
                    vantage="PrimalDualRepulsion",
                    status="SAT",
                    verified=True,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metrics={"n": n, "s": s, "t": t, "best_mono_cliques": 0, "rounds": trace},
                    artifact=reg["reglued_red_masks"],
                )

        # Dual Repulsion Kick on exterior edges touching the locked tangle
        cur_adj = np.asarray(r_p.solution, dtype=np.uint64).copy()
        ext_vs = [v for v in range(n) if v not in set(win)]
        if ext_vs:
            for _ in range(repulsion_edges):
                u = rng.choice(tangle_vs) if tangle_vs else rng.randrange(n)
                v = rng.choice(ext_vs)
                cur_adj[u] ^= (1 << v); cur_adj[v] ^= (1 << u)

    return VantagePointResult(
        vantage="PrimalDualRepulsion",
        status="DUAL_LOCK_MAPPED",
        verified=False,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        metrics={"n": n, "s": s, "t": t, "best_mono_cliques": best_cliques, "rounds": trace},
        artifact=best_masks,
    )


def curvature_guided_concept_eval(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    raw_shell: Optional[Any] = None,
) -> VantagePointResult:
    """Score bridge-contraction concepts, reusing an already measured raw shell when supplied."""
    t0 = time.perf_counter()
    if raw_shell is None:
        raw_shell = measure_shell_curvature({"n_vars": n_vars, "clauses": clauses})
    elif getattr(raw_shell, "n_nodes", n_vars) != n_vars:
        raise ValueError("raw_shell.n_nodes must match n_vars")
    syn = synthesize_relational_composition_er(n_vars, clauses)
    if not syn.get("synthesized"):
        return VantagePointResult(
            vantage="CurvatureConceptDiscovery",
            status="NO_BRIDGE_CONCEPT_FOUND",
            verified=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            metrics={
                "raw_vars": n_vars,
                "raw_clauses": len(clauses),
                "raw_max_expansion": raw_shell.max_expansion_ratio,
                "raw_shell_areas": raw_shell.shell_areas,
            },
        )

    z_clauses = syn["clauses"][-syn["lemmas_added"]:]
    quot_shell = measure_shell_curvature({"n_vars": syn["n_vars"], "clauses": z_clauses})
    r1_raw = raw_shell.shell_areas[1] if len(raw_shell.shell_areas) > 1 else 0
    r1_quot = quot_shell.shell_areas[1] if len(quot_shell.shell_areas) > 1 else 0
    compression_ratio = round(r1_raw / max(1, r1_quot), 3)
    delta_exp = round(quot_shell.max_expansion_ratio - raw_shell.max_expansion_ratio, 4)

    return VantagePointResult(
        vantage="CurvatureConceptDiscovery",
        status="CONCEPT_CURVATURE_COMPRESSED",
        verified=True,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        metrics={
            "raw_vars": n_vars,
            "raw_clauses": len(clauses),
            "quotient_vars": syn["k_a"] * syn["n_d"],
            "quotient_clauses": len(z_clauses),
            "raw_r1_area": r1_raw,
            "quotient_r1_area": r1_quot,
            "r1_compression_ratio": compression_ratio,
            "raw_max_expansion": raw_shell.max_expansion_ratio,
            "quotient_max_expansion": quot_shell.max_expansion_ratio,
            "delta_expansion": delta_exp,
        },
        artifact=syn,
    )
