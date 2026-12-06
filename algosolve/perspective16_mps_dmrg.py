"""Perspective16: Quantum-Inspired Matrix-Product-State (MPS) / DMRG Ground-State Sweeping.

Synthesizes P-vs-BQP-Research (Conjectures C-04/C-05: Hankel rank = MPS bond dimension,
effective Shannon rank exp(S_vN)) with Schollwock (Annals of Physics 2011),
Stoudenmire & White (NJP 2010), and Oseledets (SIAM 2011 TT/ALS/MALS).

Encodes CNF as a factorized active-clause SAT Hamiltonian MPO + annealed transverse mixer,
runs 2-site MALS/DMRG sweeps at chi in {4, 8}, samples right-canonical conditional bitstrings
P(x_i | x_{<i}) + 1-flip polish, and exports von Neumann entanglement-entropy S_vN(k) profiles.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


def _bcp(clauses: Sequence[Sequence[int]]) -> Tuple[Optional[List[Clause]], Dict[int, bool]]:
    units: Dict[int, bool] = {}
    cur: List[Clause] = []
    for cl in clauses:
        s = {int(l) for l in cl}
        if any(-l in s for l in s):
            continue
        if not s:
            return None, units
        cur.append(tuple(sorted(s, key=lambda x: (abs(x), x))))
    changed = True
    while changed:
        changed = False
        for cl in cur:
            if len(cl) == 1:
                lit = cl[0]
                v, val = abs(lit), lit > 0
                if v in units:
                    if units[v] != val:
                        return None, units
                else:
                    units[v] = val
                    changed = True
        if not changed:
            break
        nxt: List[Clause] = []
        for cl in cur:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v, pos = abs(lit), lit > 0
                if v in units:
                    if units[v] == pos:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return None, units
            nxt.append(tuple(rem))
        cur = nxt
    return cur, units


def _order_variables_bandwidth(active_vars: List[int], clauses: Sequence[Clause]) -> Tuple[List[int], str, int]:
    n = len(active_vars)
    if n <= 2:
        return list(active_vars), "TRIVIAL", n
    v2i = {v: i for i, v in enumerate(active_vars)}
    adj: List[Dict[int, float]] = [{} for _ in range(n)]
    cl_idx: List[List[int]] = []
    for cl in clauses:
        vs = sorted({v2i[abs(l)] for l in cl if abs(l) in v2i})
        if len(vs) >= 2:
            cl_idx.append(vs)
            w = 1.0 / (len(vs) - 1)
            for a in range(len(vs)):
                for b in range(a + 1, len(vs)):
                    u, v = vs[a], vs[b]
                    adj[u][v] = adj[u].get(v, 0.0) + w
                    adj[v][u] = adj[v].get(u, 0.0) + w

    def total_span(perm: List[int]) -> int:
        pos = [0] * n
        for p, idx in enumerate(perm):
            pos[idx] = p
        return sum(max(pos[i] for i in c) - min(pos[i] for i in c) for c in cl_idx)

    visited = [False] * n
    rcm_order: List[int] = []
    deg = [len(adj[i]) for i in range(n)]

    def bfs_far(src: int) -> int:
        seen = {src}
        q = deque([src])
        last = src
        while q:
            u = q.popleft()
            last = u
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return last

    for sc in sorted(range(n), key=lambda i: deg[i]):
        if visited[sc]:
            continue
        p0 = bfs_far(sc)
        p1 = bfs_far(p0)
        root = p0 if deg[p0] <= deg[p1] else p1
        comp_ord: List[int] = []
        q = deque([root])
        visited[root] = True
        while q:
            u = q.popleft()
            comp_ord.append(u)
            for nb in sorted((x for x in adj[u] if not visited[x]), key=lambda i: deg[i]):
                visited[nb] = True
                q.append(nb)
        rcm_order.extend(reversed(comp_ord))

    best_perm, best_span, best_name = rcm_order, total_span(rcm_order), "RCM"

    if n <= 300:
        W = np.zeros((n, n), dtype=np.float64)
        for u in range(n):
            for v, w in adj[u].items():
                W[u, v] = w
        d_vec = W.sum(axis=1)
        inv_sd = np.where(d_vec > 0.0, 1.0 / np.sqrt(np.maximum(d_vec, 1e-15)), 0.0)
        L_sym = np.eye(n) - (inv_sd[:, None] * W * inv_sd[None, :])
        evals, evecs = np.linalg.eigh(L_sym)
        kf = min(max(int(np.searchsorted(evals, 1e-9)), 1), n - 1)
        spec_order = list(np.argsort(evecs[:, kf] * inv_sd))
        ss = total_span(spec_order)
        if ss < best_span:
            best_perm, best_span, best_name = spec_order, ss, "SPECTRAL_FIEDLER"

    return [active_vars[i] for i in best_perm], best_name, best_span


def _lanczos_gs(matvec, x0: np.ndarray, max_iter: int = 8) -> Tuple[float, np.ndarray]:
    shape = x0.shape
    v = x0.ravel().astype(np.float64)
    nrm = float(np.linalg.norm(v))
    v = (np.ones_like(v) / math.sqrt(v.size)) if nrm < 1e-15 else (v / nrm)
    dim = v.size
    if dim <= 20:
        H = np.empty((dim, dim), dtype=np.float64)
        e = np.zeros(dim, dtype=np.float64)
        for j in range(dim):
            e[j] = 1.0
            H[:, j] = matvec(e.reshape(shape)).ravel()
            e[j] = 0.0
        evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
        return float(evals[0]), evecs[:, 0].reshape(shape)

    m = min(max_iter, dim)
    V = np.zeros((m, dim), dtype=np.float64)
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(m, dtype=np.float64)
    V[0] = v
    w = matvec(v.reshape(shape)).ravel()
    alphas[0] = float(np.dot(v, w))
    w = w - alphas[0] * v
    k_eff = 1
    for j in range(1, m):
        w -= V[:j].T @ (V[:j] @ w)
        beta = float(np.linalg.norm(w))
        if beta < 1e-7:
            break
        betas[j - 1] = beta
        vn = w / beta
        V[j] = vn
        k_eff = j + 1
        w = matvec(vn.reshape(shape)).ravel()
        alphas[j] = float(np.dot(vn, w))
        w = w - alphas[j] * vn - beta * V[j - 1]

    T = np.diag(alphas[:k_eff])
    if k_eff > 1:
        off = betas[: k_eff - 1]
        T += np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(T)
    gs = (evecs[:, 0] @ V[:k_eff]).reshape(shape)
    gn = float(np.linalg.norm(gs))
    if gn > 1e-15:
        gs /= gn
    return float(evals[0]), gs


class _ClauseMPOSEnv:
    def __init__(self, n: int, clauses_enc: List[Tuple[List[Tuple[int, int]], float]]):
        self.n = n
        self.c_left = [c[0][0][0] for c in clauses_enc]
        self.c_right = [c[0][-1][0] for c in clauses_enc]
        self.c_weight = [c[1] for c in clauses_enc]
        self.c_map = [{s: b for s, b in c[0]} for c in clauses_enc]
        self.cut_clauses: List[List[int]] = [[] for _ in range(n + 1)]
        self.site_local: List[List[int]] = [[] for _ in range(n)]
        self.pair_local: List[List[int]] = [[] for _ in range(max(0, n - 1))]
        for ci in range(len(clauses_enc)):
            l, r = self.c_left[ci], self.c_right[ci]
            for k in range(l + 1, r + 1):
                self.cut_clauses[k].append(ci)
            if l == r:
                self.site_local[l].append(ci)
            elif r == l + 1:
                self.pair_local[l].append(ci)
        self.L_done: List[Optional[np.ndarray]] = [None] * (n + 1)
        self.R_done: List[Optional[np.ndarray]] = [None] * (n + 1)
        self.L_act: List[Dict[int, np.ndarray]] = [{} for _ in range(n + 1)]
        self.R_act: List[Dict[int, np.ndarray]] = [{} for _ in range(n + 1)]
        self.L_done[0] = np.zeros((1, 1), dtype=np.float64)
        self.R_done[n] = np.zeros((1, 1), dtype=np.float64)

    def update_left(self, site: int, A: np.ndarray, gamma: float) -> None:
        A0, A1 = A[:, 0, :], A[:, 1, :]
        Ld = A0.T @ (self.L_done[site] @ A0) + A1.T @ (self.L_done[site] @ A1)
        if gamma != 0.0:
            Ld -= gamma * (A0.T @ A1 + A1.T @ A0)
        for ci in self.site_local[site]:
            Ab = A0 if self.c_map[ci][site] == 0 else A1
            Ld += self.c_weight[ci] * (Ab.T @ Ab)
        nxt: Dict[int, np.ndarray] = {}
        for ci, M in self.L_act[site].items():
            if site in self.c_map[ci]:
                Ab = A0 if self.c_map[ci][site] == 0 else A1
                Mn = Ab.T @ (M @ Ab)
            else:
                Mn = A0.T @ (M @ A0) + A1.T @ (M @ A1)
            if self.c_right[ci] == site:
                Ld += self.c_weight[ci] * Mn
            else:
                nxt[ci] = Mn
        for ci in self.cut_clauses[site + 1]:
            if self.c_left[ci] == site:
                Ab = A0 if self.c_map[ci][site] == 0 else A1
                nxt[ci] = Ab.T @ Ab
        self.L_done[site + 1] = Ld
        self.L_act[site + 1] = nxt

    def update_right(self, site: int, B: np.ndarray, gamma: float) -> None:
        B0, B1 = B[:, 0, :], B[:, 1, :]
        Rd = B0 @ (self.R_done[site + 1] @ B0.T) + B1 @ (self.R_done[site + 1] @ B1.T)
        if gamma != 0.0:
            Rd -= gamma * (B0 @ B1.T + B1 @ B0.T)
        for ci in self.site_local[site]:
            Bb = B0 if self.c_map[ci][site] == 0 else B1
            Rd += self.c_weight[ci] * (Bb @ Bb.T)
        nxt: Dict[int, np.ndarray] = {}
        for ci, M in self.R_act[site + 1].items():
            if site in self.c_map[ci]:
                Bb = B0 if self.c_map[ci][site] == 0 else B1
                Mn = Bb @ (M @ Bb.T)
            else:
                Mn = B0 @ (M @ B0.T) + B1 @ (M @ B1.T)
            if self.c_left[ci] == site:
                Rd += self.c_weight[ci] * Mn
            else:
                nxt[ci] = Mn
        for ci in self.cut_clauses[site]:
            if self.c_right[ci] == site:
                Bb = B0 if self.c_map[ci][site] == 0 else B1
                nxt[ci] = Bb @ Bb.T
        self.R_done[site] = Rd
        self.R_act[site] = nxt

    def apply_2site(self, site: int, theta: np.ndarray, gamma: float) -> np.ndarray:
        out = np.einsum("ab,bsdr->asdr", self.L_done[site], theta)
        out += np.einsum("asdr,qr->asdq", theta, self.R_done[site + 2])
        if gamma != 0.0:
            out -= gamma * (theta[:, ::-1, :, :] + theta[:, :, ::-1, :])
        for ci in self.site_local[site]:
            b = self.c_map[ci][site]
            out[:, b, :, :] += self.c_weight[ci] * theta[:, b, :, :]
        for ci in self.site_local[site + 1]:
            b = self.c_map[ci][site + 1]
            out[:, :, b, :] += self.c_weight[ci] * theta[:, :, b, :]
        for ci in self.pair_local[site]:
            b0, b1 = self.c_map[ci][site], self.c_map[ci][site + 1]
            out[:, b0, b1, :] += self.c_weight[ci] * theta[:, b0, b1, :]
        L_act, R_act = self.L_act[site], self.R_act[site + 2]
        for ci in set(L_act.keys()) | set(R_act.keys()):
            w = self.c_weight[ci]
            Lm, Rm = L_act.get(ci), R_act.get(ci)
            cmap = self.c_map[ci]
            b0 = cmap.get(site, -1)
            b1 = cmap.get(site + 1, -1)
            s0 = slice(b0, b0 + 1) if b0 >= 0 else slice(None)
            s1 = slice(b1, b1 + 1) if b1 >= 0 else slice(None)
            sub = theta[:, s0, s1, :]
            if Lm is not None and Rm is not None:
                out[:, s0, s1, :] += w * np.einsum("ab,bsdr,qr->asdq", Lm, sub, Rm)
            elif Lm is not None:
                out[:, s0, s1, :] += w * np.einsum("ab,bsdr->asdr", Lm, sub)
            else:
                out[:, s0, s1, :] += w * np.einsum("asdr,qr->asdq", sub, Rm)
        return out


def _polish_1flip(active_vars: Sequence[int], clauses: Sequence[Clause], assign: Dict[int, bool], max_flips: int = 800, seed: int = 7) -> Tuple[Dict[int, bool], int]:
    import random
    rng = random.Random(seed)
    asg = dict(assign)
    pos_occ: Dict[int, List[int]] = {v: [] for v in active_vars}
    neg_occ: Dict[int, List[int]] = {v: [] for v in active_vars}
    sat_cnt = [0] * len(clauses)
    unsat: List[int] = []
    upos = [-1] * len(clauses)
    for ci, cl in enumerate(clauses):
        cnt = 0
        for l in cl:
            v = abs(l)
            (pos_occ[v] if l > 0 else neg_occ[v]).append(ci)
            if asg.get(v, False) == (l > 0):
                cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            upos[ci] = len(unsat)
            unsat.append(ci)

    for _ in range(max_flips):
        if not unsat:
            return asg, 0
        cl = clauses[unsat[rng.randrange(len(unsat))]]
        best_v, best_brk = abs(cl[0]), 1 << 30
        for l in cl:
            v = abs(l)
            dec = pos_occ[v] if asg[v] else neg_occ[v]
            brk = sum(1 for c2 in dec if sat_cnt[c2] == 1)
            if brk < best_brk:
                best_brk, best_v = brk, v
        chosen = best_v if (best_brk == 0 or rng.random() > 0.25) else abs(cl[rng.randrange(len(cl))])
        old = asg[chosen]
        asg[chosen] = not old
        dec, inc = (pos_occ[chosen], neg_occ[chosen]) if old else (neg_occ[chosen], pos_occ[chosen])
        for ci in dec:
            sat_cnt[ci] -= 1
            if sat_cnt[ci] == 0:
                upos[ci] = len(unsat)
                unsat.append(ci)
        for ci in inc:
            if sat_cnt[ci] == 0:
                idx = upos[ci]
                last = unsat.pop()
                if idx < len(unsat):
                    unsat[idx] = last
                    upos[last] = idx
                upos[ci] = -1
            sat_cnt[ci] += 1
    return asg, len(unsat)


def Perspective16(
    spec: Mapping[str, Any],
    *,
    chi_schedule: Sequence[int] = (4, 8),
    n_samples: int = 24,
    polish_flips: int = 800,
    seed: int = 2026,
) -> PerspectiveResult:
    """Matrix-Product-State (MPS) / Quantum-Inspired DMRG Ground-State Sweeping."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    res_clauses, forced_units = _bcp(raw_clauses)
    if res_clauses is None:
        return PerspectiveResult(
            perspective="Perspective16", domain="cnf", status="UNSAT",
            classification="UNIT_CONTRADICTION", resolved_stage="STAGE_0_UNIT_UNSAT",
            verified=True, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    if not res_clauses:
        model = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
        return PerspectiveResult(
            perspective="Perspective16", domain="cnf", status="SAT",
            classification="UNIT_COLLAPSE", resolved_stage="STAGE_0_UNIT_SAT",
            verified=_verify_cnf_model(raw_clauses, model), solution=model,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    active_vars = sorted({abs(l) for cl in res_clauses for l in cl})
    n = len(active_vars)
    if n < 2:
        for val in (False, True):
            m = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
            m[active_vars[0]] = val
            if _verify_cnf_model(raw_clauses, m):
                return PerspectiveResult(
                    perspective="Perspective16", domain="cnf", status="SAT",
                    classification="MPS_TRIVIAL_SAT", resolved_stage="STAGE_0_TRIVIAL_SAT",
                    verified=True, solution=m, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
        return PerspectiveResult(
            perspective="Perspective16", domain="cnf", status="UNSAT",
            classification="MPS_TRIVIAL_UNSAT", resolved_stage="STAGE_0_TRIVIAL_UNSAT",
            verified=True, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Stage 1: Bandwidth-minimizing ordering
    ordered_vars, order_alg, span = _order_variables_bandwidth(active_vars, res_clauses)
    v2site = {v: i for i, v in enumerate(ordered_vars)}
    clauses_enc: List[Tuple[List[Tuple[int, int]], float]] = []
    for cl in res_clauses:
        terms = sorted((v2site[abs(l)], 0 if l > 0 else 1) for l in cl)
        clauses_enc.append((terms, 1.0))

    env = _ClauseMPOSEnv(n, clauses_enc)
    rng = np.random.default_rng(seed)

    # Initialize right-canonical product-state MPS (chi=1)
    mps: List[np.ndarray] = []
    for _ in range(n):
        vec = rng.normal(size=(1, 2, 1))
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        mps.append(vec)

    cut_entropy = np.zeros(n - 1, dtype=np.float64)
    best_energy = float("inf")
    best_unsat = len(res_clauses) + 1

    # Stage 2: 2-site MALS/DMRG sweeps across chi_schedule
    for chi_max in chi_schedule:
        for gamma in (0.35, 0.0):
            # Build right environments
            for i in range(n - 1, 0, -1):
                cL, _, cR = mps[i].shape
                Q, R = np.linalg.qr(mps[i].reshape(cL, 2 * cR).T)
                B = Q.T.reshape(-1, 2, cR)
                mps[i] = B
                mps[i - 1] = np.einsum("asr,rb->asb", mps[i - 1], R.T)
                env.update_right(i, B, gamma)

            # Left-to-right 2-site sweep
            for i in range(n - 1):
                theta0 = np.einsum("asr,rdq->asdq", mps[i], mps[i + 1])
                e_val, theta = _lanczos_gs(lambda x: env.apply_2site(i, x, gamma), theta0, max_iter=8)
                best_energy = min(best_energy, e_val)
                cL, _, _, cR = theta.shape
                U, S, Vt = np.linalg.svd(theta.reshape(cL * 2, 2 * cR), full_matrices=False)
                k_keep = min(chi_max, S.size)
                S_k = S[:k_keep]
                sn = float(np.linalg.norm(S_k))
                if sn > 1e-15:
                    S_k = S_k / sn
                p2 = S_k * S_k
                cut_entropy[i] = float(-np.sum(p2 * np.log(p2 + 1e-30)))
                A = U[:, :k_keep].reshape(cL, 2, k_keep)
                B = (S_k[:, None] * Vt[:k_keep, :]).reshape(k_keep, 2, cR)
                mps[i], mps[i + 1] = A, B
                env.update_left(i, A, gamma)

            # Right-to-left 2-site sweep (leaving MPS right-canonical at site 0!)
            for i in range(n - 2, -1, -1):
                theta0 = np.einsum("asr,rdq->asdq", mps[i], mps[i + 1])
                e_val, theta = _lanczos_gs(lambda x: env.apply_2site(i, x, gamma), theta0, max_iter=8)
                best_energy = min(best_energy, e_val)
                cL, _, _, cR = theta.shape
                U, S, Vt = np.linalg.svd(theta.reshape(cL * 2, 2 * cR), full_matrices=False)
                k_keep = min(chi_max, S.size)
                S_k = S[:k_keep]
                sn = float(np.linalg.norm(S_k))
                if sn > 1e-15:
                    S_k = S_k / sn
                p2 = S_k * S_k
                cut_entropy[i] = float(-np.sum(p2 * np.log(p2 + 1e-30)))
                A = (U[:, :k_keep] * S_k[None, :]).reshape(cL, 2, k_keep)
                B = Vt[:k_keep, :].reshape(k_keep, 2, cR)
                mps[i], mps[i + 1] = A, B
                env.update_right(i + 1, B, gamma)

        # Stage 3: Right-canonical conditional MPS sampling P(x_i | x_{<i}) + 1-flip polish
        for shot in range(n_samples):
            v_state = np.array([1.0], dtype=np.float64)
            cand: Dict[int, bool] = {}
            for i in range(n):
                B0 = v_state @ mps[i][:, 0, :]
                B1 = v_state @ mps[i][:, 1, :]
                p0 = float(np.dot(B0, B0))
                p1 = float(np.dot(B1, B1))
                tot = p0 + p1 + 1e-30
                if shot == 0:
                    bit = 1 if p1 > p0 else 0
                else:
                    bit = 1 if rng.random() < (p1 / tot) else 0
                cand[ordered_vars[i]] = bool(bit == 1)
                v_state = B1 if bit == 1 else B0
                vn = float(np.linalg.norm(v_state))
                if vn > 1e-15:
                    v_state /= vn

            polished, u_cnt = _polish_1flip(active_vars, res_clauses, cand, max_flips=polish_flips, seed=seed + shot)
            if u_cnt < best_unsat:
                best_unsat = u_cnt
            if u_cnt == 0:
                full_m = {v: forced_units.get(v, False) for v in range(1, n_vars + 1)}
                full_m.update(polished)
                if _verify_cnf_model(raw_clauses, full_m):
                    return PerspectiveResult(
                        perspective="Perspective16", domain="cnf", status="SAT",
                        classification="MPS_DMRG_GROUND_STATE_SAT",
                        resolved_stage=f"STAGE_3_MPS_CHI{chi_max}_SAT",
                        verified=True, solution=full_m,
                        metrics={
                            "chi_used": chi_max, "ordering": order_alg, "span": span,
                            "max_entropy_S_vN": round(float(np.max(cut_entropy)), 4),
                            "max_eff_bond_rank": round(float(math.exp(float(np.max(cut_entropy)))), 3),
                        },
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )

    # Stage 4: Export entanglement-entropy bottleneck profile for MetaLoop & Perspective7
    top_cuts = np.argsort(-cut_entropy)[: min(5, n - 1)].tolist()
    bottleneck_vars = sorted({ordered_vars[k] for k in top_cuts} | {ordered_vars[k + 1] for k in top_cuts})
    return PerspectiveResult(
        perspective="Perspective16", domain="cnf", status="OBSTRUCTED",
        classification="MPS_ENTANGLEMENT_GAP_OPEN",
        resolved_stage="STAGE_4_ENTROPY_PROFILE_EXPORT",
        verified=False,
        metrics={
            "ordering": order_alg, "span": span,
            "best_unsat": best_unsat,
            "max_entropy_S_vN": round(float(np.max(cut_entropy)), 4),
            "max_eff_bond_rank": round(float(math.exp(float(np.max(cut_entropy)))), 3),
            "bottleneck_cuts": top_cuts,
            "bottleneck_vars_for_p7_metaloop": bottleneck_vars,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
