"""
algosolve.koopman — Native C11 F_2 Polynomial Koopman Closure, O(log T) Prediction &
Quotient-Space Shortest-Path Navigation.

Computes exact finite-dimensional Koopman linearizations of nonlinear F_2^n dynamical
systems without enumerating the 2^n state space, then uses the exact linearized
quotient for:
  1. O(d^3 log T) exact ultra-horizon prediction (T up to 2^62 steps)
  2. Provably shortest control-word navigation in quotient space
  3. Automatic discovery of invariant subspaces and low-rank predictable observables
"""
from __future__ import annotations

from collections import deque
import ctypes
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np

from ._native import LIB


@dataclass
class NavigationResult:
    found: bool
    status: str  # "found" | "unreachable" | "visited_cap"
    actions: Tuple[str, ...]
    action_indices: Tuple[int, ...]
    path_length: int
    visited_states: int
    elapsed_ms: float


@dataclass
class KoopmanModel:
    n_vars: int
    action_names: Tuple[str, ...]
    obs_names: Tuple[str, ...]
    status: str  # "exact" | "truncated_dim" | "truncated_terms"
    dim: int
    total_basis_terms: int
    words: int
    basis_polys: Tuple[Tuple[int, ...], ...]
    K: Tuple[np.ndarray, ...]  # each shape (dim, words), dtype=uint64
    C: np.ndarray              # shape (n_obs, words), dtype=uint64
    elapsed_ms: float

    @property
    def is_exact(self) -> bool:
        return self.status == "exact"

    def lift(self, state_mask: int) -> np.ndarray:
        """Lift a state x in F_2^n (as uint64 bitmask) to its Koopman feature vector in F_2^d."""
        v = np.zeros(self.words, dtype=np.uint64)
        x = int(state_mask)
        for i, poly in enumerate(self.basis_polys):
            parity = 0
            for m in poly:
                if (x & m) == m:
                    parity ^= 1
            if parity:
                v[i >> 6] |= np.uint64(1 << (i & 63))
        return v

    def readout(self, v: np.ndarray) -> Tuple[int, ...]:
        """Read out exact observable bits y = C * v over F_2."""
        out = []
        for r in range(len(self.obs_names)):
            parity = 0
            for w in range(self.words):
                parity ^= (int(self.C[r, w]) & int(v[w])).bit_count() & 1
            out.append(parity)
        return tuple(out)

    def predict_pow(self, state_mask: int, steps: int, action: Union[int, str] = 0) -> Tuple[int, ...]:
        """Exact O(d^3 log T) prediction of observables after `steps` applications of `action`."""
        a_idx = self.action_names.index(action) if isinstance(action, str) else int(action)
        v0 = np.ascontiguousarray(self.lift(state_mask), dtype=np.uint64)
        out_v = np.zeros(self.words, dtype=np.uint64)
        Ka = np.ascontiguousarray(self.K[a_idx], dtype=np.uint64)
        LIB.algo_koopman_predict_pow(
            self.dim,
            self.words,
            Ka.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            v0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint64(int(steps)),
            out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return self.readout(out_v)

    def predict_word(self, state_mask: int, word: Sequence[Union[int, str]]) -> Tuple[int, ...]:
        """Exact prediction of observables after applying a sequence of actions."""
        v = self.lift(state_mask)
        for act in word:
            a_idx = self.action_names.index(act) if isinstance(act, str) else int(act)
            Ka = self.K[a_idx]
            nxt = np.zeros(self.words, dtype=np.uint64)
            for i in range(self.dim):
                parity = 0
                for w in range(self.words):
                    parity ^= (int(Ka[i, w]) & int(v[w])).bit_count() & 1
                if parity:
                    nxt[i >> 6] |= np.uint64(1 << (i & 63))
            v = nxt
        return self.readout(v)

    def navigate(
        self,
        state_mask: int,
        target_obs: Mapping[Union[int, str], int],
        max_depth: int = 64,
        max_visited: int = 1_000_000,
    ) -> NavigationResult:
        """Find a provably shortest action sequence steering `state_mask` to `target_obs` in quotient space."""
        t0 = time.perf_counter()
        target_mask = 0
        target_val = 0
        for k, val in target_obs.items():
            r = self.obs_names.index(k) if isinstance(k, str) else int(k)
            target_mask |= (1 << r)
            if int(val) & 1:
                target_val |= (1 << r)

        v0 = self.lift(state_mask)
        if 64 < self.dim <= 256 and len(self.obs_names) <= 64:
            K_mw = np.ascontiguousarray(np.stack(self.K, axis=0), dtype=np.uint64)
            C_mw = np.ascontiguousarray(self.C, dtype=np.uint64)
            v0_mw = np.ascontiguousarray(v0, dtype=np.uint64)
            out_acts = np.zeros(max_depth + 1, dtype=np.int32)
            out_vis = ctypes.c_int(0)
            rc = LIB.algo_koopman_navigate_uni_mw(
                self.dim, self.words, len(self.action_names),
                K_mw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                len(self.obs_names), C_mw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                v0_mw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint64(target_mask), ctypes.c_uint64(target_val),
                int(max_depth), int(max_visited),
                out_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(out_vis),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            if rc >= 0:
                idxs = tuple(int(out_acts[i]) for i in range(rc))
                return NavigationResult(True, "found", tuple(self.action_names[i] for i in idxs), idxs, rc, out_vis.value, dt)
            return NavigationResult(False, "visited_cap" if rc == -2 else "unreachable", (), (), -1, out_vis.value, dt)

        if self.dim <= 64 and len(self.obs_names) <= 64:
            K_u64 = np.ascontiguousarray(
                np.concatenate([Ka[:, 0] for Ka in self.K]).astype(np.uint64)
            )
            C_u64 = np.ascontiguousarray(self.C[:, 0].astype(np.uint64))
            out_acts = np.zeros(max_depth + 1, dtype=np.int32)
            out_vis = ctypes.c_int(0)
            rc = LIB.algo_koopman_navigate_u64(
                self.dim,
                len(self.action_names),
                K_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                len(self.obs_names),
                C_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_uint64(int(v0[0])),
                ctypes.c_uint64(target_mask),
                ctypes.c_uint64(target_val),
                int(max_depth),
                int(max_visited),
                out_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(out_vis),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            if rc >= 0:
                idxs = tuple(int(out_acts[i]) for i in range(rc))
                names = tuple(self.action_names[i] for i in idxs)
                return NavigationResult(True, "found", names, idxs, rc, out_vis.value, dt)
            st = "visited_cap" if rc == -2 else "unreachable"
            return NavigationResult(False, st, (), (), -1, out_vis.value, dt)

        # General-width Python BFS fallback for dim > 64
        from collections import deque

        def matches(vec: np.ndarray) -> bool:
            ob = 0
            for r in range(len(self.obs_names)):
                p = 0
                for w in range(self.words):
                    p ^= (int(self.C[r, w]) & int(vec[w])).bit_count() & 1
                if p:
                    ob |= (1 << r)
            return (ob & target_mask) == (target_val & target_mask)

        if matches(v0):
            return NavigationResult(True, "found", (), (), 0, 1, (time.perf_counter() - t0) * 1000.0)

        start_key = v0.tobytes()
        parent: Dict[bytes, Tuple[bytes, int]] = {start_key: (b"", -1)}
        q = deque([(v0, 0)])
        while q:
            cur, dep = q.popleft()
            if dep >= max_depth:
                continue
            cur_key = cur.tobytes()
            for a_idx, Ka in enumerate(self.K):
                nxt = np.zeros(self.words, dtype=np.uint64)
                for i in range(self.dim):
                    p = 0
                    for w in range(self.words):
                        p ^= (int(Ka[i, w]) & int(cur[w])).bit_count() & 1
                    if p:
                        nxt[i >> 6] |= np.uint64(1 << (i & 63))
                nk = nxt.tobytes()
                if nk in parent:
                    continue
                if len(parent) >= max_visited:
                    return NavigationResult(
                        False, "visited_cap", (), (), -1, len(parent), (time.perf_counter() - t0) * 1000.0
                    )
                parent[nk] = (cur_key, a_idx)
                if matches(nxt):
                    idxs_rev = []
                    k = nk
                    while k != start_key:
                        pk, act = parent[k]
                        idxs_rev.append(act)
                        k = pk
                    idxs = tuple(reversed(idxs_rev))
                    names = tuple(self.action_names[i] for i in idxs)
                    return NavigationResult(
                        True, "found", names, idxs, len(idxs), len(parent), (time.perf_counter() - t0) * 1000.0
                    )
                q.append((nxt, dep + 1))

        return NavigationResult(False, "unreachable", (), (), -1, len(parent), (time.perf_counter() - t0) * 1000.0)


def build_koopman_closure(
    n_vars: int,
    actions: Mapping[str, Sequence[Sequence[int]]],
    observables: Mapping[str, Sequence[int]],
    max_dim: int = 256,
    max_terms_per_poly: int = 16384,
) -> KoopmanModel:
    """Compute the exact symbolic F_2 Koopman closure in native C11.

    Parameters
    ----------
    n_vars : int
        State dimension n (<= 64).
    actions : Mapping[str, Sequence[Sequence[int]]]
        Map action_name -> list of n coordinate polynomials, where each polynomial is
        a sequence of uint64 monomial bitmasks (0 = constant 1, 1<<i = x_i, (1<<i)|(1<<j) = x_i*x_j).
    observables : Mapping[str, Sequence[int]]
        Map obs_name -> polynomial (sequence of uint64 monomial bitmasks).
    max_dim : int
        Maximum Koopman feature dimension before returning `truncated_dim`.
    max_terms_per_poly : int
        Safety cap on sparse monomial terms per intermediate polynomial.
    """
    t0 = time.perf_counter()
    action_names = tuple(actions.keys())
    obs_names = tuple(observables.keys())
    n_actions = len(action_names)
    n_obs = len(obs_names)
    words = (max_dim + 63) // 64

    act_off_list = [0]
    act_terms_list: List[int] = []
    for name in action_names:
        coords = actions[name]
        if len(coords) != n_vars:
            raise ValueError(f"Action '{name}' has {len(coords)} coordinates, expected {n_vars}")
        for poly in coords:
            act_terms_list.extend(int(m) for m in poly)
            act_off_list.append(len(act_terms_list))

    obs_off_list = [0]
    obs_terms_list: List[int] = []
    for name in obs_names:
        poly = observables[name]
        obs_terms_list.extend(int(m) for m in poly)
        obs_off_list.append(len(obs_terms_list))

    act_off = np.ascontiguousarray(act_off_list, dtype=np.int32)
    act_terms = np.ascontiguousarray(act_terms_list if act_terms_list else [0], dtype=np.uint64)
    obs_off = np.ascontiguousarray(obs_off_list, dtype=np.int32)
    obs_terms = np.ascontiguousarray(obs_terms_list if obs_terms_list else [0], dtype=np.uint64)

    out_dim = ctypes.c_int(0)
    out_total_terms = ctypes.c_int(0)
    out_K = np.zeros((n_actions, max_dim, words), dtype=np.uint64)
    out_C = np.zeros((n_obs, words), dtype=np.uint64)
    out_basis_off = np.zeros(max_dim + 1, dtype=np.int32)
    max_out_terms = max_dim * 256
    out_basis_terms = np.zeros(max_out_terms, dtype=np.uint64)

    rc = LIB.algo_koopman_closure(
        int(n_vars),
        int(n_actions),
        act_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        act_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        int(n_obs),
        obs_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        obs_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        int(max_dim),
        int(max_terms_per_poly),
        ctypes.byref(out_dim),
        ctypes.byref(out_total_terms),
        out_K.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_basis_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_basis_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        int(max_out_terms),
    )

    dt = (time.perf_counter() - t0) * 1000.0
    d = out_dim.value
    eff_words = max(1, (d + 63) // 64)
    status_map = {0: "exact", 1: "truncated_dim", 2: "truncated_terms"}
    status = status_map.get(rc, f"unknown_{rc}")

    basis_polys = tuple(
        tuple(int(out_basis_terms[k]) for k in range(int(out_basis_off[i]), int(out_basis_off[i + 1])))
        for i in range(d)
    )
    K_list = tuple(np.ascontiguousarray(out_K[a, :d, :eff_words]) for a in range(n_actions))
    C_mat = np.ascontiguousarray(out_C[:, :eff_words])

    return KoopmanModel(
        n_vars=n_vars,
        action_names=action_names,
        obs_names=obs_names,
        status=status,
        dim=d,
        total_basis_terms=out_total_terms.value,
        words=eff_words,
        basis_polys=basis_polys,
        K=K_list,
        C=C_mat,
        elapsed_ms=dt,
    )


def simulate_nonlinear(
    n_vars: int,
    actions: Mapping[str, Sequence[Sequence[int]]],
    state_mask: int,
    word: Sequence[str],
) -> int:
    """Direct bit-level ground-truth simulator for independent verification."""
    x = int(state_mask)
    for act in word:
        coords = actions[act]
        nxt = 0
        for v in range(n_vars):
            parity = 0
            for m in coords[v]:
                if (x & m) == m:
                    parity ^= 1
            if parity:
                nxt |= (1 << v)
        x = nxt
    return x


def eval_observable(poly: Sequence[int], state_mask: int) -> int:
    """Evaluate a single F_2 ANF polynomial at `state_mask`."""
    x = int(state_mask)
    p = 0
    for m in poly:
        if (x & m) == m:
            p ^= 1
    return p


def discover_predictable_observables(
    n_vars: int,
    actions: Mapping[str, Sequence[Sequence[int]]],
    max_dim: int = 64,
) -> List[Dict[str, object]]:
    """Sweep every coordinate x_0..x_{n-1} to discover invariant subspaces & low-rank observables."""
    results = []
    for i in range(n_vars):
        m = build_koopman_closure(n_vars, actions, {f"x{i}": [1 << i]}, max_dim=max_dim)
        results.append({
            "observable": f"x{i}",
            "coord": i,
            "status": m.status,
            "dim": m.dim,
            "basis_terms": m.total_basis_terms,
            "elapsed_ms": m.elapsed_ms,
        })
    results.sort(key=lambda r: (0 if r["status"] == "exact" else 1, r["dim"], r["basis_terms"]))
    return results


def _navigate_bidir_method(
    self: KoopmanModel,
    state_mask: int,
    target_state_mask: int,
    max_depth: int = 32,
    max_visited_per_side: int = 500_000,
) -> NavigationResult:
    """Bidirectional Meet-in-the-Middle shortest-path navigation (O(b^{L/2})) for invertible Koopman quotients."""
    t0 = time.perf_counter()
    if self.dim > 64:
        return _navigate_bidir_arbitrary_py(
            self,
            state_mask=state_mask,
            target_state_mask=target_state_mask,
            max_depth=max_depth,
            max_visited_per_side=max_visited_per_side,
            t0=t0,
        )
    v0 = int(self.lift(state_mask)[0])
    vt = int(self.lift(target_state_mask)[0])
    K_u64 = np.ascontiguousarray(
        np.concatenate([Ka[:, 0] for Ka in self.K]).astype(np.uint64)
    )
    out_acts = np.zeros(max_depth + 1, dtype=np.int32)
    out_vis = ctypes.c_int(0)
    rc = LIB.algo_koopman_navigate_bidir_u64(
        self.dim,
        len(self.action_names),
        K_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_uint64(v0),
        ctypes.c_uint64(vt),
        int(max_depth),
        int(max_visited_per_side),
        out_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(out_vis),
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if rc >= 0:
        idxs = tuple(int(out_acts[i]) for i in range(rc))
        names = tuple(self.action_names[i] for i in idxs)
        return NavigationResult(True, "found", names, idxs, rc, out_vis.value, dt)
    st = {-1: "unreachable", -2: "visited_cap", -3: "singular_action"}.get(rc, f"error_{rc}")
    return NavigationResult(False, st, (), (), -1, out_vis.value, dt)


KoopmanModel.navigate_bidir = _navigate_bidir_method  # type: ignore[attr-defined]


def _pack_u64_words_to_int(arr: np.ndarray) -> int:
    acc = 0
    for w_i, word in enumerate(arr):
        acc |= int(word) << (64 * w_i)
    return acc


def _gf2_mat_to_row_ints(mat: np.ndarray, dim: int) -> list[int]:
    return [_pack_u64_words_to_int(mat[i]) for i in range(dim)]


def _gf2_apply_rows_int(rows: Sequence[int], vec: int) -> int:
    out = 0
    for i, r in enumerate(rows):
        if (r & vec).bit_count() & 1:
            out |= 1 << i
    return out


def _gf2_invert_rows_int(rows: Sequence[int], dim: int) -> list[int] | None:
    a = list(rows)
    inv = [1 << i for i in range(dim)]
    for col in range(dim):
        piv = -1
        for r in range(col, dim):
            if (a[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            return None
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            inv[col], inv[piv] = inv[piv], inv[col]
        for r in range(dim):
            if r != col and ((a[r] >> col) & 1):
                a[r] ^= a[col]
                inv[r] ^= inv[col]
    return inv


def _navigate_bidir_arbitrary_py(
    self: KoopmanModel,
    *,
    state_mask: int,
    target_state_mask: int,
    max_depth: int,
    max_visited_per_side: int,
    t0: float,
) -> NavigationResult:
    """Exact arbitrary-width GF(2) bidirectional Meet-in-the-Middle fallback for Koopman dim > 64."""
    v0 = _pack_u64_words_to_int(self.lift(state_mask))
    vt = _pack_u64_words_to_int(self.lift(target_state_mask))
    if v0 == vt:
        return NavigationResult(True, "found", (), (), 0, 1, (time.perf_counter() - t0) * 1000.0)
    fwd_mats = [_gf2_mat_to_row_ints(Ka, self.dim) for Ka in self.K]
    inv_mats: list[list[int]] = []
    for rows in fwd_mats:
        inv = _gf2_invert_rows_int(rows, self.dim)
        if inv is None:
            return NavigationResult(False, "singular_action", (), (), -1, 0, (time.perf_counter() - t0) * 1000.0)
        inv_mats.append(inv)
    n_acts = len(fwd_mats)
    fwd_seen: dict[int, tuple[int, ...]] = {v0: ()}
    bwd_seen: dict[int, tuple[int, ...]] = {vt: ()}
    fwd_front: list[int] = [v0]
    bwd_front: list[int] = [vt]
    fwd_depth = 0
    bwd_depth = 0
    capped = False
    while fwd_front and bwd_front and (fwd_depth + bwd_depth) < max_depth:
        expand_fwd = len(fwd_front) <= len(bwd_front)
        if expand_fwd:
            nxt_front: list[int] = []
            for cur in fwd_front:
                path = fwd_seen[cur]
                for a_i in range(n_acts):
                    nv = _gf2_apply_rows_int(fwd_mats[a_i], cur)
                    if nv in fwd_seen:
                        continue
                    npath = (*path, a_i)
                    if nv in bwd_seen:
                        full = npath + tuple(reversed(bwd_seen[nv]))
                        names = tuple(self.action_names[i] for i in full)
                        return NavigationResult(
                            True, "found", names, full, len(full),
                            len(fwd_seen) + len(bwd_seen) + 1,
                            (time.perf_counter() - t0) * 1000.0,
                        )
                    if len(fwd_seen) >= max_visited_per_side:
                        capped = True
                        break
                    fwd_seen[nv] = npath
                    nxt_front.append(nv)
                if capped:
                    break
            fwd_front = nxt_front
            fwd_depth += 1
        else:
            nxt_front = []
            for cur in bwd_front:
                path = bwd_seen[cur]
                for a_i in range(n_acts):
                    pv = _gf2_apply_rows_int(inv_mats[a_i], cur)
                    if pv in bwd_seen:
                        continue
                    npath = (*path, a_i)
                    if pv in fwd_seen:
                        full = fwd_seen[pv] + tuple(reversed(npath))
                        names = tuple(self.action_names[i] for i in full)
                        return NavigationResult(
                            True, "found", names, full, len(full),
                            len(fwd_seen) + len(bwd_seen) + 1,
                            (time.perf_counter() - t0) * 1000.0,
                        )
                    if len(bwd_seen) >= max_visited_per_side:
                        capped = True
                        break
                    bwd_seen[pv] = npath
                    nxt_front.append(pv)
                if capped:
                    break
            bwd_front = nxt_front
            bwd_depth += 1
        if capped:
            break
    return NavigationResult(
        False,
        "visited_cap" if capped else "unreachable",
        (), (), -1,
        len(fwd_seen) + len(bwd_seen),
        (time.perf_counter() - t0) * 1000.0,
    )


def _navigate_adjoint_arbitrary_py(
    self: KoopmanModel,
    *,
    state_mask: int,
    active_idx: Sequence[int],
    target_bits: int,
    max_depth: int,
    max_fwd_states: int,
    max_bwd_ops: int,
    t0: float,
) -> NavigationResult:
    """Exact arbitrary-width singular-safe adjoint pullback Meet-in-the-Middle fallback."""
    v0 = _pack_u64_words_to_int(self.lift(state_mask))
    k_rows = [_gf2_mat_to_row_ints(Ka, self.dim) for Ka in self.K]
    h0 = tuple(_pack_u64_words_to_int(self.C[r]) for r in active_idx)

    def _eval_h(h_rows: tuple[int, ...], vec: int) -> int:
        out = 0
        for j, hr in enumerate(h_rows):
            if (hr & vec).bit_count() & 1:
                out |= 1 << j
        return out

    def _pullback_h(h_rows: tuple[int, ...], act_rows: Sequence[int]) -> tuple[int, ...]:
        res: list[int] = []
        for hr in h_rows:
            acc = 0
            m = hr
            while m:
                lsb = m & -m
                acc ^= act_rows[lsb.bit_length() - 1]
                m ^= lsb
            res.append(acc)
        return tuple(res)

    if _eval_h(h0, v0) == target_bits:
        return NavigationResult(True, "found", (), (), 0, 1, (time.perf_counter() - t0) * 1000.0)

    n_acts = len(k_rows)
    fwd_depth = max_depth // 2
    bwd_depth = max_depth - fwd_depth

    fwd_seen: dict[int, tuple[int, ...]] = {v0: ()}
    q_fwd: deque[tuple[int, int]] = deque([(v0, 0)])
    capped = False
    while q_fwd:
        cur, d = q_fwd.popleft()
        if d >= fwd_depth:
            continue
        p = fwd_seen[cur]
        for a_i in range(n_acts):
            nv = _gf2_apply_rows_int(k_rows[a_i], cur)
            if nv in fwd_seen:
                continue
            np_path = (*p, a_i)
            if _eval_h(h0, nv) == target_bits:
                names = tuple(self.action_names[i] for i in np_path)
                return NavigationResult(
                    True, "found", names, np_path, len(np_path),
                    len(fwd_seen) + 1, (time.perf_counter() - t0) * 1000.0,
                )
            if len(fwd_seen) >= max_fwd_states:
                capped = True
                break
            fwd_seen[nv] = np_path
            q_fwd.append((nv, d + 1))
        if capped:
            break

    fwd_items = sorted(fwd_seen.items(), key=lambda kv: len(kv[1]))
    bwd_seen: dict[tuple[int, ...], tuple[int, ...]] = {h0: ()}
    q_bwd: deque[tuple[tuple[int, ...], int]] = deque([(h0, 0)])
    best_path: tuple[int, ...] | None = None
    while q_bwd:
        cur_h, d = q_bwd.popleft()
        if d >= bwd_depth:
            continue
        p = bwd_seen[cur_h]
        for a_i in range(n_acts):
            nh = _pullback_h(cur_h, k_rows[a_i])
            if nh in bwd_seen:
                continue
            np_path = (a_i, *p)
            for fv, fpath in fwd_items:
                if _eval_h(nh, fv) == target_bits:
                    cand = fpath + np_path
                    if best_path is None or len(cand) < len(best_path):
                        best_path = cand
                    break
            if best_path is not None and len(best_path) <= d + 1:
                names = tuple(self.action_names[i] for i in best_path)
                return NavigationResult(
                    True, "found", names, best_path, len(best_path),
                    len(fwd_seen) + len(bwd_seen) + 1, (time.perf_counter() - t0) * 1000.0,
                )
            if len(bwd_seen) >= max_bwd_ops:
                capped = True
                break
            bwd_seen[nh] = np_path
            q_bwd.append((nh, d + 1))
        if capped:
            break

    if best_path is not None:
        names = tuple(self.action_names[i] for i in best_path)
        return NavigationResult(
            True, "found", names, best_path, len(best_path),
            len(fwd_seen) + len(bwd_seen), (time.perf_counter() - t0) * 1000.0,
        )
    return NavigationResult(
        False,
        "visited_cap" if capped else "unreachable",
        (), (), -1,
        len(fwd_seen) + len(bwd_seen),
        (time.perf_counter() - t0) * 1000.0,
    )


@dataclass
class DistilledInvariants:
    koopman: KoopmanModel
    conservation_laws: Tuple[Tuple[int, ...], ...]
    iterations: int
    initial_monomials: int
    distilled_dim: int
    elapsed_ms: float


def _f2_nullspace_cols(rows: List[int], ncols: int) -> List[int]:
    """Return basis of {c in F_2^{ncols} : M c = 0} as list of int bitmasks of width `ncols`."""
    pivots: Dict[int, int] = {}
    for r in rows:
        v = r
        while v:
            b = v.bit_length() - 1
            if b in pivots:
                v ^= pivots[b]
            else:
                pivots[b] = v
                break
    # Back-substitute to RREF
    for b in sorted(pivots.keys()):
        rb = pivots[b]
        for ob in list(pivots.keys()):
            if ob != b and ((pivots[ob] >> b) & 1):
                pivots[ob] ^= rb
    piv_cols = set(pivots.keys())
    basis: List[int] = []
    for f in range(ncols):
        if f in piv_cols:
            continue
        vec = 1 << f
        for pb, prow in pivots.items():
            if (prow >> f) & 1:
                vec |= (1 << pb)
        basis.append(vec)
    return basis


def _f2_solve_coords(basis_cols: List[int], target_col: int) -> int:
    """Express target_col (bitmask over rows) as XOR of basis_cols; return bitmask over basis indices."""
    # Incremental echelon with coordinate tracking
    pivots: Dict[int, Tuple[int, int]] = {}
    for idx, col in enumerate(basis_cols):
        v = col
        c = 1 << idx
        while v:
            b = v.bit_length() - 1
            if b in pivots:
                pv, pc = pivots[b]
                v ^= pv
                c ^= pc
            else:
                pivots[b] = (v, c)
                break
    v = target_col
    c = 0
    while v:
        b = v.bit_length() - 1
        if b in pivots:
            pv, pc = pivots[b]
            v ^= pv
            c ^= pc
        else:
            raise RuntimeError("Target vector not in invariant subspace span")
    return c


def distill_koopman_invariants(
    n_vars: int,
    actions: Mapping[str, Sequence[Sequence[int]]],
    max_degree: int = 2,
    include_constant: bool = True,
    max_terms_per_poly: int = 16384,
) -> DistilledInvariants:
    """Backward fixed-point distillation of the provably maximal degree-<=D Koopman-invariant
    subspace S_inf = intersection_a { g in S_inf : g o F_a in S_inf } and all exact
    nonlinear conservation laws g(F_a(x)) = g(x) across all 2^n states (zero state enumeration).
    """
    from itertools import combinations

    t0 = time.perf_counter()
    action_names = tuple(actions.keys())

    # 1. Enumerate monomial basis M_D of degree <= max_degree
    monomials: List[int] = []
    if include_constant:
        monomials.append(0)
    for deg in range(1, max_degree + 1):
        for comb in combinations(range(n_vars), deg):
            m = 0
            for bit in comb:
                m |= (1 << bit)
            monomials.append(m)
    P = len(monomials)
    mon_to_idx = {m: i for i, m in enumerate(monomials)}

    # 2. Compute exact symbolic pullbacks U_{F_a}(m_j) ONCE per action in C11+OpenMP
    in_off = np.arange(P + 1, dtype=np.int32)
    in_terms = np.ascontiguousarray(monomials, dtype=np.uint64)
    out_cap = max(P * 256, 65536)

    # Store pullback of each (action, j) as list of monomial bitmasks
    pullbacks: List[List[Tuple[int, ...]]] = []
    extra_mon_to_idx: Dict[int, int] = {}

    for name in action_names:
        coords = actions[name]
        act_off_l = [0]
        act_terms_l: List[int] = []
        for poly in coords:
            act_terms_l.extend(int(m) for m in poly)
            act_off_l.append(len(act_terms_l))
        act_off = np.ascontiguousarray(act_off_l, dtype=np.int32)
        act_terms = np.ascontiguousarray(act_terms_l if act_terms_l else [0], dtype=np.uint64)
        out_off = np.zeros(P + 1, dtype=np.int32)
        out_terms = np.zeros(out_cap, dtype=np.uint64)
        rc = LIB.algo_koopman_pullback_batch(
            int(n_vars),
            act_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            act_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(P),
            in_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            in_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(max_terms_per_poly),
            out_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_terms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(out_cap),
        )
        if rc != 0:
            raise RuntimeError(f"Pullback overflow on action '{name}' (increase out_cap or max_terms_per_poly)")
        act_pb: List[Tuple[int, ...]] = []
        for j in range(P):
            terms_j = tuple(int(out_terms[k]) for k in range(int(out_off[j]), int(out_off[j + 1])))
            act_pb.append(terms_j)
            for m in terms_j:
                if m not in mon_to_idx and m not in extra_mon_to_idx:
                    extra_mon_to_idx[m] = len(extra_mon_to_idx)
        pullbacks.append(act_pb)

    n_extra = len(extra_mon_to_idx)
    # Build exact column bitmasks for P_a^{head} (width P) and P_a^{tail} (width n_extra)
    P_head: List[List[int]] = []
    P_tail: List[List[int]] = []
    for act_pb in pullbacks:
        hc: List[int] = []
        tc: List[int] = []
        for terms_j in act_pb:
            hmask = 0
            tmask = 0
            for m in terms_j:
                if m in mon_to_idx:
                    hmask ^= (1 << mon_to_idx[m])
                else:
                    tmask ^= (1 << extra_mon_to_idx[m])
            hc.append(hmask)
            tc.append(tmask)
        P_head.append(hc)
        P_tail.append(tc)

    # 3. Fixed-point subspace contraction: S_0 = F_2^P, S_{k+1} = { g in S_k : U_{F_a}(g) in S_k for all a }
    B_cols: List[int] = [1 << i for i in range(P)]  # each entry is a P-bit column mask in M_D
    iterations = 0

    while len(B_cols) > 0:
        iterations += 1
        r = len(B_cols)
        # Left nullspace N_k of B_cols (each row is a P-bit mask orthogonal to all B_cols)
        # Rows of B_cols^T are B_cols; nullspace of B_cols^T gives N_k!
        N_rows = _f2_nullspace_cols(B_cols, P)

        # Build constraint rows of width r across all actions
        constraint_rows: List[int] = []
        for a_idx in range(len(action_names)):
            hc = P_head[a_idx]
            tc = P_tail[a_idx]
            # For each basis col j=0..r-1, compute img_head[j] (P-bit) and img_tail[j] (n_extra-bit)
            img_head = [0] * r
            img_tail = [0] * r
            for j, bcol in enumerate(B_cols):
                m = bcol
                ih = 0
                it = 0
                while m:
                    lsb = m & -m
                    idx = lsb.bit_length() - 1
                    ih ^= hc[idx]
                    it ^= tc[idx]
                    m ^= lsb
                img_head[j] = ih
                img_tail[j] = it

            # Tail constraints: every extra monomial row must vanish
            if n_extra > 0:
                tail_union = 0
                for it in img_tail:
                    tail_union |= it
                tu = tail_union
                while tu:
                    lsb = tu & -tu
                    ebit = lsb.bit_length() - 1
                    row_mask = 0
                    for j in range(r):
                        if (img_tail[j] >> ebit) & 1:
                            row_mask |= (1 << j)
                    if row_mask:
                        constraint_rows.append(row_mask)
                    tu ^= lsb

            # Head constraints: N_k * img_head * c = 0
            for nrow in N_rows:
                row_mask = 0
                for j in range(r):
                    if (nrow & img_head[j]).bit_count() & 1:
                        row_mask |= (1 << j)
                if row_mask:
                    constraint_rows.append(row_mask)

        ker = _f2_nullspace_cols(constraint_rows, r)
        if len(ker) == r:
            break  # Exact fixed point S_inf reached!
        # Contract basis B_{k+1} = B_k * ker
        next_B: List[int] = []
        for cvec in ker:
            new_col = 0
            m = cvec
            while m:
                lsb = m & -m
                j = lsb.bit_length() - 1
                new_col ^= B_cols[j]
                m ^= lsb
            next_B.append(new_col)
        B_cols = next_B

    # 4. Extract exact Koopman matrices K_a and non-trivial conservation laws on S_inf
    d = len(B_cols)
    words = max(1, (d + 63) // 64)
    basis_polys: List[Tuple[int, ...]] = []
    for bcol in B_cols:
        terms = []
        m = bcol
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            terms.append(monomials[idx])
            m ^= lsb
        terms.sort()
        basis_polys.append(tuple(terms))

    K_list: List[np.ndarray] = []
    cons_rows: List[int] = []  # constraints for sum_j c_j (U_a(g_j) ^ g_j) = 0 (width d)

    for a_idx in range(len(action_names)):
        hc = P_head[a_idx]
        Ka = np.zeros((d, words), dtype=np.uint64)
        # For each basis poly g_i, U_a(g_i) = sum_j Ka[i, j] g_j
        # So action on column vector c (for poly sum_i c_i g_i) has transpose Ka^T:
        # (U_a(g_i) ^ g_i) = sum_j (Ka[i,j] ^ delta_{ij}) g_j
        # For sum_i c_i (U_a(g_i) ^ g_i) = 0, for every j: sum_i c_i (Ka[i,j] ^ delta_{ij}) = 0
        col_masks = [0] * d  # col_masks[j] has bit i set if Ka[i,j] ^ delta_{ij} == 1
        for i, bcol in enumerate(B_cols):
            m = bcol
            ih = 0
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                ih ^= hc[idx]
                m ^= lsb
            coord_mask = _f2_solve_coords(B_cols, ih)
            cm = coord_mask
            while cm:
                lsb = cm & -cm
                j = lsb.bit_length() - 1
                Ka[i, j >> 6] |= np.uint64(1 << (j & 63))
                cm ^= lsb
            diff_mask = coord_mask ^ (1 << i)
            dm = diff_mask
            while dm:
                lsb = dm & -dm
                j = lsb.bit_length() - 1
                col_masks[j] |= (1 << i)
                dm ^= lsb
        K_list.append(Ka)
        for cm_j in col_masks:
            if cm_j:
                cons_rows.append(cm_j)

    # Extract non-trivial conservation laws (exclude constant polynomial 1 = (0,))
    cons_ker = _f2_nullspace_cols(cons_rows, d) if d > 0 else []
    conservation_laws: List[Tuple[int, ...]] = []
    for cvec in cons_ker:
        poly_mask = 0
        m = cvec
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            poly_mask ^= B_cols[i]
            m ^= lsb
        # Drop constant 0 or constant 1
        if poly_mask == 0:
            continue
        if include_constant and poly_mask == 1:
            continue
        terms = []
        pm = poly_mask
        while pm:
            lsb = pm & -pm
            idx = lsb.bit_length() - 1
            terms.append(monomials[idx])
            pm ^= lsb
        terms.sort()
        conservation_laws.append(tuple(terms))

    C_mat = np.zeros((d, words), dtype=np.uint64)
    for i in range(d):
        C_mat[i, i >> 6] = np.uint64(1 << (i & 63))

    dt = (time.perf_counter() - t0) * 1000.0
    km = KoopmanModel(
        n_vars=n_vars,
        action_names=action_names,
        obs_names=tuple(f"g{i}" for i in range(d)),
        status="exact",
        dim=d,
        total_basis_terms=sum(len(p) for p in basis_polys),
        words=words,
        basis_polys=tuple(basis_polys),
        K=tuple(K_list),
        C=C_mat,
        elapsed_ms=dt,
    )
    return DistilledInvariants(
        koopman=km,
        conservation_laws=tuple(conservation_laws),
        iterations=iterations,
        initial_monomials=P,
        distilled_dim=d,
        elapsed_ms=dt,
    )


def _navigate_adjoint_method(
    self: KoopmanModel,
    state_mask: int,
    target_obs: Mapping[Union[int, str], int],
    max_depth: int = 32,
    max_fwd_states: int = 100_000,
    max_bwd_ops: int = 50_000,
) -> NavigationResult:
    """Singular-safe Adjoint Pullback Meet-in-the-Middle shortest-path navigation (arbitrary dim & obs count).
    Pulls back the partial readout hyperplane H_{aw} = H_w * K_a without requiring invertible K_a."""
    t0 = time.perf_counter()
    active_idx = []
    target_bits = 0
    for idx, (k, val) in enumerate(target_obs.items()):
        r = self.obs_names.index(k) if isinstance(k, str) else int(k)
        active_idx.append(r)
        if int(val) & 1:
            target_bits |= (1 << idx)
    m = len(active_idx)
    if m == 0:
        raise ValueError("navigate_adjoint requires len(target_obs) >= 1")
    if self.dim > 256 or m > 64:
        return _navigate_adjoint_arbitrary_py(
            self,
            state_mask=state_mask,
            active_idx=active_idx,
            target_bits=target_bits,
            max_depth=max_depth,
            max_fwd_states=max_fwd_states,
            max_bwd_ops=max_bwd_ops,
            t0=t0,
        )

    v0_vec = np.ascontiguousarray(self.lift(state_mask), dtype=np.uint64)
    K_mw = np.ascontiguousarray(np.stack(self.K, axis=0), dtype=np.uint64)
    C_mw = np.ascontiguousarray(self.C[active_idx, :], dtype=np.uint64)
    out_acts = np.zeros(max_depth + 1, dtype=np.int32)
    out_fwd = ctypes.c_int(0)
    out_bwd = ctypes.c_int(0)

    rc = LIB.algo_koopman_navigate_adjoint_mw(
        self.dim,
        self.words,
        len(self.action_names),
        K_mw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        m,
        C_mw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        v0_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_uint64(target_bits),
        int(max_depth),
        int(max_fwd_states),
        int(max_bwd_ops),
        out_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(out_fwd),
        ctypes.byref(out_bwd),
    )
    dt = (time.perf_counter() - t0) * 1000.0
    total_vis = out_fwd.value + out_bwd.value
    if rc >= 0:
        idxs = tuple(int(out_acts[i]) for i in range(rc))
        names = tuple(self.action_names[i] for i in idxs)
        return NavigationResult(True, "found", names, idxs, rc, total_vis, dt)
    st = "visited_cap" if rc == -2 else "unreachable"
    return NavigationResult(False, st, (), (), -1, total_vis, dt)


KoopmanModel.navigate_adjoint = _navigate_adjoint_method  # type: ignore[attr-defined]
