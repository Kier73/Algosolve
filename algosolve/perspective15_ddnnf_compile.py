"""Perspective15: Component-Cached d-DNNF Knowledge Compilation & Exact #SAT Collapse.

Synthesizes Navigable-Compute-main (NCR-008/010/011 counted residual DAGs) and
P-NP-main (PNG-001, SFI-002) with Darwiche (JACM 2001 / ECAI 2004 c2d),
Thurley (SAT 2006 sharpSAT), Lagniez & Marquis (IJCAI 2017 D4), and
Sharma et al. (LPAR 2018 KUS) uniform sampling. Pure Python, zero dependencies.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .perspectives import PerspectiveResult, _verify_cnf_model

Clause = Tuple[int, ...]


def _norm_clause(cl: Sequence[int]) -> Optional[Clause]:
    s = {int(l) for l in cl}
    for l in s:
        if -l in s:
            return None
    return tuple(sorted(s, key=lambda x: (abs(x), x)))


def _bcp_and_simplify(
    clauses: Tuple[Clause, ...],
    assign_lit: Optional[int] = None,
) -> Tuple[bool, Tuple[int, ...], Tuple[Clause, ...]]:
    units: Dict[int, bool] = {}
    queue: List[int] = []
    if assign_lit is not None:
        units[abs(assign_lit)] = assign_lit > 0
        queue.append(assign_lit)

    cur: List[Clause] = list(clauses)
    for cl in cur:
        if not cl:
            return False, (), ()
        if len(cl) == 1:
            l = cl[0]
            v, val = abs(l), l > 0
            if v in units:
                if units[v] != val:
                    return False, (), ()
            else:
                units[v] = val
                queue.append(l)

    while queue:
        queue.clear()
        nxt: List[Clause] = []
        for cl in cur:
            sat = False
            rem: List[int] = []
            for l in cl:
                v = abs(l)
                if v in units:
                    if units[v] == (l > 0):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return False, (), ()
            if len(rem) == 1:
                l = rem[0]
                v, val = abs(l), l > 0
                if v in units:
                    if units[v] != val:
                        return False, (), ()
                else:
                    units[v] = val
                    queue.append(l)
            else:
                nxt.append(tuple(rem))
        cur = nxt

    return True, tuple(sorted((v if val else -v) for v, val in units.items())), tuple(sorted(set(cur)))


def _connected_components(clauses: Tuple[Clause, ...]) -> List[Tuple[Tuple[int, ...], Tuple[Clause, ...]]]:
    if not clauses:
        return []
    var_to_cls: Dict[int, List[int]] = {}
    for ci, cl in enumerate(clauses):
        for l in cl:
            var_to_cls.setdefault(abs(l), []).append(ci)
    vis_v: Set[int] = set()
    vis_c: Set[int] = set()
    comps: List[Tuple[Tuple[int, ...], Tuple[Clause, ...]]] = []
    for v0 in sorted(var_to_cls):
        if v0 in vis_v:
            continue
        stack = [v0]
        vis_v.add(v0)
        cv: List[int] = []
        cc: List[Clause] = []
        while stack:
            v = stack.pop()
            cv.append(v)
            for ci in var_to_cls[v]:
                if ci not in vis_c:
                    vis_c.add(ci)
                    cl = clauses[ci]
                    cc.append(cl)
                    for l in cl:
                        u = abs(l)
                        if u not in vis_v:
                            vis_v.add(u)
                            stack.append(u)
        comps.append((tuple(sorted(cv)), tuple(sorted(cc))))
    comps.sort(key=lambda item: (len(item[0]), len(item[1]), item[0][0]))
    return comps


@dataclass(frozen=True)
class DDNNFNode:
    kind: str  # "AND" or "DEC"
    scope_size: int
    units: Tuple[int, ...] = ()
    children: Tuple[int, ...] = ()
    var: int = 0
    hi: int = 0
    lo: int = 0
    mc: int = 0


@dataclass
class Perspective15Deduction:
    compiled_complete: bool
    exact_model_count: Optional[int]
    backbone_units: Dict[int, bool] = field(default_factory=dict)
    component_counts: List[Optional[int]] = field(default_factory=list)
    unsat_certificate: Optional[str] = None
    dag_nodes: int = 0
    cache_hits: int = 0
    and_splits: int = 0


class DDNNFCompiler:
    def __init__(self, max_nodes: int = 40_000) -> None:
        self.max_nodes = max_nodes
        self.nodes: List[DDNNFNode] = []
        self.cache: Dict[Tuple[Clause, ...], int] = {}
        self.cache_hits = 0
        self.and_splits = 0
        self.aborted = False

    def _scope_size(self, nid: int) -> int:
        return 0 if nid < 2 else self.nodes[nid - 2].scope_size

    def _mc(self, nid: int) -> int:
        return nid if nid <= 1 else self.nodes[nid - 2].mc

    def _add_node(self, node: DDNNFNode) -> int:
        if len(self.nodes) >= self.max_nodes:
            self.aborted = True
            return -1
        self.nodes.append(node)
        return len(self.nodes) + 1

    def _pick_branch_var(self, comp_vars: Tuple[int, ...], clauses: Tuple[Clause, ...]) -> int:
        scores: Dict[int, float] = {v: 0.0 for v in comp_vars}
        for cl in clauses:
            w = (2.0 ** (-len(cl))) + 0.1
            for l in cl:
                scores[abs(l)] += w
        return max(comp_vars, key=lambda v: (scores[v], -v))

    def compile_component(self, comp_vars: Tuple[int, ...], clauses: Tuple[Clause, ...]) -> int:
        if self.aborted:
            return -1
        if not clauses:
            return 1
        cached = self.cache.get(clauses)
        if cached is not None:
            self.cache_hits += 1
            return cached

        v = self._pick_branch_var(comp_vars, clauses)
        s = len(comp_vars)
        hi_id = self._compile_branch(clauses, v)
        if self.aborted:
            return -1
        lo_id = self._compile_branch(clauses, -v)
        if self.aborted:
            return -1

        if hi_id == 0 and lo_id == 0:
            self.cache[clauses] = 0
            return 0

        c_hi = (self._mc(hi_id) << ((s - 1) - self._scope_size(hi_id))) if hi_id != 0 else 0
        c_lo = (self._mc(lo_id) << ((s - 1) - self._scope_size(lo_id))) if lo_id != 0 else 0
        nid = self._add_node(DDNNFNode(kind="DEC", scope_size=s, var=v, hi=hi_id, lo=lo_id, mc=c_hi + c_lo))
        if nid == -1:
            return -1
        self.cache[clauses] = nid
        return nid

    def _compile_branch(self, clauses: Tuple[Clause, ...], lit: int) -> int:
        ok, forced, res_cls = _bcp_and_simplify(clauses, assign_lit=lit)
        if not ok:
            return 0
        extra_units = tuple(u for u in forced if u != lit)
        comps = _connected_components(res_cls)
        if not extra_units and not comps:
            return 1
        if not extra_units and len(comps) == 1:
            return self.compile_component(comps[0][0], comps[0][1])

        child_ids: List[int] = []
        child_scope = 0
        prod_mc = 1
        for cvars, ccls in comps:
            cid = self.compile_component(cvars, ccls)
            if self.aborted:
                return -1
            if cid == 0:
                return 0
            if cid != 1:
                child_ids.append(cid)
                child_scope += self._scope_size(cid)
                prod_mc *= self._mc(cid)

        if len(comps) > 1:
            self.and_splits += 1
        if not extra_units and len(child_ids) == 1:
            return child_ids[0]
        if not extra_units and not child_ids:
            return 1
        return self._add_node(
            DDNNFNode(kind="AND", scope_size=len(extra_units) + child_scope, units=extra_units, children=tuple(child_ids), mc=prod_mc)
        )

    def analyze_subdag(self, scope_vars: Sequence[int], root_id: int) -> Tuple[int, Dict[int, bool]]:
        if root_id == 0:
            return 0, {}
        if root_id == 1:
            return 1 << len(scope_vars), {}
        root_nd = self.nodes[root_id - 2]
        free_root = len(scope_vars) - root_nd.scope_size
        total_models = root_nd.mc << free_root

        outer: Dict[int, int] = {root_id: 1 << free_root}
        forced_pos: Dict[int, int] = {}
        forced_neg: Dict[int, int] = {}

        for nid in range(root_id, 1, -1):
            mult = outer.get(nid, 0)
            if mult == 0:
                continue
            nd = self.nodes[nid - 2]
            if nd.kind == "DEC":
                if nd.hi != 0:
                    em = mult << ((nd.scope_size - 1) - self._scope_size(nd.hi))
                    forced_pos[nd.var] = forced_pos.get(nd.var, 0) + em * self._mc(nd.hi)
                    if nd.hi >= 2:
                        outer[nd.hi] = outer.get(nd.hi, 0) + em
                if nd.lo != 0:
                    em = mult << ((nd.scope_size - 1) - self._scope_size(nd.lo))
                    forced_neg[nd.var] = forced_neg.get(nd.var, 0) + em * self._mc(nd.lo)
                    if nd.lo >= 2:
                        outer[nd.lo] = outer.get(nd.lo, 0) + em
            else:
                nm = mult * nd.mc
                for l in nd.units:
                    if l > 0:
                        forced_pos[l] = forced_pos.get(l, 0) + nm
                    else:
                        forced_neg[-l] = forced_neg.get(-l, 0) + nm
                for cid in nd.children:
                    if cid >= 2:
                        outer[cid] = outer.get(cid, 0) + mult * (nd.mc // self._mc(cid))

        backbones: Dict[int, bool] = {}
        for v in scope_vars:
            if forced_pos.get(v, 0) == total_models:
                backbones[v] = True
            elif forced_neg.get(v, 0) == total_models:
                backbones[v] = False
        return total_models, backbones

    def extract_witness(self, n_vars: int, root_id: int, rng: Optional[random.Random] = None) -> Optional[Dict[int, bool]]:
        if root_id == 0:
            return None
        model: Dict[int, bool] = {}
        stack = [root_id]
        while stack:
            nid = stack.pop()
            if nid < 2:
                continue
            nd = self.nodes[nid - 2]
            if nd.kind == "AND":
                for l in nd.units:
                    model[abs(l)] = l > 0
                stack.extend(nd.children)
            else:
                c_hi = (self._mc(nd.hi) << ((nd.scope_size - 1) - self._scope_size(nd.hi))) if nd.hi != 0 else 0
                c_lo = (self._mc(nd.lo) << ((nd.scope_size - 1) - self._scope_size(nd.lo))) if nd.lo != 0 else 0
                choose_hi = (c_hi > 0) if rng is None else (rng.randrange(c_hi + c_lo) < c_hi)
                if choose_hi:
                    model[nd.var] = True
                    stack.append(nd.hi)
                else:
                    model[nd.var] = False
                    stack.append(nd.lo)
        for v in range(1, n_vars + 1):
            if v not in model:
                model[v] = bool(rng.getrandbits(1)) if rng is not None else False
        return model


def Perspective15(
    spec: Mapping[str, Any],
    *,
    max_nodes: int = 30_000,
    sample_seed: Optional[int] = None,
) -> PerspectiveResult:
    """Component-Cached d-DNNF Knowledge Compilation & Exact #SAT Collapse."""
    t0 = time.perf_counter()
    raw_clauses = spec.get("clauses", [])
    n_vars = int(spec.get("n_vars", 0))
    if n_vars == 0 and raw_clauses:
        n_vars = max(abs(int(l)) for cl in raw_clauses for l in cl)

    norm_cls = tuple(c for c in (_norm_clause(cl) for cl in raw_clauses) if c is not None)
    ok, root_units, res_cls = _bcp_and_simplify(norm_cls)
    if not ok:
        ded = Perspective15Deduction(True, 0, unsat_certificate="DDNNF_ROOT_BCP_UNSAT")
        return PerspectiveResult(
            perspective="Perspective15", domain="cnf", status="UNSAT",
            classification="DDNNF_ROOT_BCP_UNSAT", resolved_stage="STAGE_1_ROOT_BCP_UNSAT",
            verified=True, metrics={"model_count": 0, "deduction": ded},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    comps = _connected_components(res_cls)
    compiler = DDNNFCompiler(max_nodes=max_nodes)
    partial_backbones: Dict[int, bool] = {abs(l): (l > 0) for l in root_units}
    comp_counts: List[Optional[int]] = []
    child_ids: List[int] = []
    child_scope = 0
    prod_mc = 1

    for idx, (cvars, ccls) in enumerate(comps):
        cid = compiler.compile_component(cvars, ccls)
        if compiler.aborted:
            comp_counts.append(None)
            continue
        if cid == 0:
            ded = Perspective15Deduction(
                True, 0, partial_backbones, comp_counts + [0],
                f"DDNNF_COMPONENT_{idx}_UNSAT", len(compiler.nodes), compiler.cache_hits, compiler.and_splits,
            )
            return PerspectiveResult(
                perspective="Perspective15", domain="cnf", status="UNSAT",
                classification="DDNNF_COMPONENT_UNSAT", resolved_stage="STAGE_2_COMPONENT_UNSAT",
                verified=True,
                metrics={"model_count": 0, "dag_nodes": len(compiler.nodes), "cache_hits": compiler.cache_hits, "deduction": ded},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        c_mc, c_bb = compiler.analyze_subdag(cvars, cid)
        comp_counts.append(c_mc)
        partial_backbones.update(c_bb)
        if cid != 1:
            child_ids.append(cid)
            child_scope += compiler._scope_size(cid)
            prod_mc *= compiler._mc(cid)

    if compiler.aborted:
        ded = Perspective15Deduction(
            False, None, partial_backbones, comp_counts, None,
            len(compiler.nodes), compiler.cache_hits, compiler.and_splits,
        )
        return PerspectiveResult(
            perspective="Perspective15", domain="cnf",
            status="PARTIAL_REDUCTION" if partial_backbones else "OBSTRUCTED",
            classification="DDNNF_PARTIAL_BACKBONES" if partial_backbones else "DDNNF_NODE_BUDGET_EXHAUSTED",
            resolved_stage="STAGE_2_BUDGET_REFUSAL", verified=False,
            metrics={"backbone_units_found": len(partial_backbones), "dag_nodes": len(compiler.nodes), "deduction": ded},
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if not root_units and len(child_ids) == 1:
        root_id = child_ids[0]
    elif not root_units and not child_ids:
        root_id = 1
    else:
        root_id = compiler._add_node(
            DDNNFNode(kind="AND", scope_size=len(root_units) + child_scope, units=root_units, children=tuple(child_ids), mc=prod_mc)
        )

    total_mc, all_bb = compiler.analyze_subdag(range(1, n_vars + 1), root_id)
    rng = random.Random(sample_seed) if sample_seed is not None else None
    model = compiler.extract_witness(n_vars, root_id, rng=rng)
    ver = bool(model is not None and _verify_cnf_model(raw_clauses, model))

    ded = Perspective15Deduction(
        True, total_mc, all_bb, comp_counts, None,
        len(compiler.nodes), compiler.cache_hits, compiler.and_splits,
    )
    return PerspectiveResult(
        perspective="Perspective15", domain="cnf",
        status="SAT" if ver else "OBSTRUCTED",
        classification="DDNNF_COMPILED_EXACT_SAT",
        resolved_stage="STAGE_3_DDNNF_COMPILED_SAT",
        verified=ver,
        solution=model if ver else None,
        metrics={
            "model_count": total_mc,
            "backbone_count": len(all_bb),
            "dag_nodes": len(compiler.nodes),
            "cache_hits": compiler.cache_hits,
            "and_splits": compiler.and_splits,
            "deduction": ded,
        },
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
