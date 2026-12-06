"""Open-ended, non-capped Invariant Taxonomy for AlgoSolve.

Provides an extensible runtime registry (`InvariantRecord`, `InvariantTaxonomy`,
`DEFAULT_INVARIANT_TAXONOMY`) for structural obstructions, certificates, and
boundary-lift invariants discovered across AlgoSolve perspectives.

Design principles:
- NO fixed enum or hard cap on invariant types or count. Invariant IDs and
  families are open-ended strings.
- Every invariant carries a lifecycle status in
  {"CERTIFIED", "PROVISIONAL", "HYPOTHESIZED"} and can be dynamically
  registered, refined, merged, or split at runtime with full lineage tracking.
- `classify_or_hypothesize(result, spec)` attaches all matching registered
  invariants OR automatically mints a deterministic PROVISIONAL invariant
  signature whenever an unrecognized obstruction telemetry pattern is observed.
- `tag_result_invariants(result, spec, taxonomy=...)` provides a lightweight
  hook for tagging any `PerspectiveResult` or solver telemetry dict in place.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

VALID_INVARIANT_STATUSES: frozenset[str] = frozenset(
    {"CERTIFIED", "PROVISIONAL", "HYPOTHESIZED"}
)

_STATUS_RANK: Dict[str, int] = {
    "HYPOTHESIZED": 0,
    "PROVISIONAL": 1,
    "CERTIFIED": 2,
}

_OBSTRUCTION_STATUSES: frozenset[str] = frozenset(
    {
        "UNSAT",
        "OBSTRUCTED",
        "ALGEBRAICALLY_UNREACHABLE",
        "FAILED",
        "REFUSED",
        "TIMEOUT",
        "UNKNOWN",
    }
)

_OBSTRUCTION_TEXT_TOKENS: Tuple[str, ...] = (
    "obstruction",
    "unsat",
    "tangle",
    "frustrat",
    "refusal",
    "unreachable",
    "contradiction",
    "exhausted",
    "failed",
    "defect",
    "boundary",
    "cocycle",
    "coboundary",
    "deficiency",
    "syzygy",
    "shell",
    "mus_core",
    "conflict",
)

_VOLATILE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "invariants",
        "invariant_ids",
        "elapsed_ms",
        "lifted_model",
        "decoded_coloring",
        "solution",
        "model",
        "synthesized_model",
        "guarded_xor_vars",
        "guarded_clause_ids",
        "slack_clause_ids",
        "mcs_clause_ids",
        "candidate_core_ids",
    }
)

_OBSTRUCTION_METRIC_HINT_KEYS: frozenset[str] = frozenset(
    {
        "boundary_type",
        "obstruction_type",
        "deficiency",
        "mus_size",
        "mcs_clause_ids",
        "frustrated_bonds",
        "monochromatic_cliques",
        "defect",
        "shell_radius",
        "radial_shell_index",
        "spherical_shell_defect",
        "energy_gap",
        "unsolved_clauses",
    }
)

MatcherFn = Callable[[Any, Optional[Mapping[str, Any]]], bool]


def _validate_status(status: str) -> str:
    norm = str(status).strip().upper()
    if norm not in VALID_INVARIANT_STATUSES:
        raise ValueError(
            f"Invalid invariant status {status!r}; expected one of "
            f"{sorted(VALID_INVARIANT_STATUSES)}."
        )
    return norm


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    if not slug:
        slug = "unrecognized_obstruction"
    return slug[:max_len].rstrip("_")


def _extract_telemetry_features(
    result: Any,
    spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract a normalized, lightweight feature view from a PerspectiveResult or mapping."""
    if isinstance(result, Mapping):
        perspective = str(result.get("perspective", "") or "")
        domain = str(result.get("domain", "") or "")
        status = str(result.get("status", "") or "").upper()
        classification = str(result.get("classification", "") or "")
        resolved_stage = str(result.get("resolved_stage", "") or "")
        verified = result.get("verified", None)
        raw_metrics = result.get("metrics")
        if isinstance(raw_metrics, Mapping):
            metrics: Dict[str, Any] = dict(raw_metrics)
        else:
            metrics = {
                k: v
                for k, v in result.items()
                if k
                not in {
                    "perspective",
                    "domain",
                    "status",
                    "classification",
                    "resolved_stage",
                    "verified",
                    "solution",
                    "elapsed_ms",
                    "metrics",
                }
            }
    else:
        perspective = str(getattr(result, "perspective", "") or "")
        domain = str(getattr(result, "domain", "") or "")
        status = str(getattr(result, "status", "") or "").upper()
        classification = str(getattr(result, "classification", "") or "")
        resolved_stage = str(getattr(result, "resolved_stage", "") or "")
        verified = getattr(result, "verified", None)
        raw_metrics = getattr(result, "metrics", None)
        metrics = dict(raw_metrics) if isinstance(raw_metrics, Mapping) else {}

    if not domain and isinstance(spec, Mapping):
        domain = str(spec.get("type", spec.get("domain", "unknown")) or "unknown")
    if not domain:
        domain = "unknown"

    boundary_type = str(metrics.get("boundary_type", "") or "")
    obstruction_type = str(metrics.get("obstruction_type", "") or "")
    native_reason = str(metrics.get("native_reason", "") or "")
    lift_transform = str(metrics.get("lift_transform", "") or "")

    spec_tags: List[str] = []
    spec_hints: List[str] = []
    if isinstance(spec, Mapping):
        raw_tags = spec.get("tags")
        if isinstance(raw_tags, (list, tuple, set)):
            spec_tags = [str(t) for t in raw_tags]
        elif isinstance(raw_tags, str):
            spec_tags = [raw_tags]
        for key in ("name", "problem", "family", "geometry", "hint", "description"):
            val = spec.get(key)
            if isinstance(val, str) and val:
                spec_hints.append(val)

    # Compute codimension / lift delta if present in metrics
    codimension: Optional[int] = None
    if isinstance(metrics.get("deficiency"), (int, float)) and metrics["deficiency"] > 0:
        codimension = int(metrics["deficiency"])
    elif isinstance(metrics.get("mcs_clause_ids"), (list, tuple, set)):
        codimension = len(metrics["mcs_clause_ids"])
    elif (
        isinstance(metrics.get("lifted_k"), int)
        and isinstance(metrics.get("original_k"), int)
        and metrics["lifted_k"] > metrics["original_k"]
    ):
        codimension = metrics["lifted_k"] - metrics["original_k"]
    elif (
        isinstance(metrics.get("lifted_n_vars"), int)
        and isinstance(metrics.get("original_n_vars"), int)
        and metrics["lifted_n_vars"] > metrics["original_n_vars"]
    ):
        codimension = metrics["lifted_n_vars"] - metrics["original_n_vars"]

    structural_metric_keys = sorted(
        str(k) for k in metrics.keys() if str(k) not in _VOLATILE_METRIC_KEYS
    )

    text_blob = " ".join(
        part
        for part in [
            perspective,
            domain,
            status,
            classification,
            resolved_stage,
            boundary_type,
            obstruction_type,
            native_reason,
            lift_transform,
            *spec_tags,
            *spec_hints,
        ]
        if part
    ).lower()

    fp_payload = {
        "domain": domain.lower(),
        "status": status,
        "classification": classification.upper(),
        "boundary_type": boundary_type.upper(),
        "obstruction_type": obstruction_type.upper(),
        "metric_keys": structural_metric_keys,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]

    return {
        "perspective": perspective,
        "domain": domain,
        "status": status,
        "classification": classification,
        "resolved_stage": resolved_stage,
        "verified": verified,
        "metrics": metrics,
        "boundary_type": boundary_type,
        "obstruction_type": obstruction_type,
        "native_reason": native_reason,
        "lift_transform": lift_transform,
        "codimension": codimension,
        "spec_tags": spec_tags,
        "structural_metric_keys": structural_metric_keys,
        "text_blob": text_blob,
        "telemetry_fingerprint": fingerprint,
    }


def _is_obstruction_telemetry(features: Mapping[str, Any]) -> bool:
    """Return True when telemetry indicates an obstruction, refusal, or boundary pattern."""
    status = str(features.get("status", "")).upper()
    if status in _OBSTRUCTION_STATUSES:
        return True
    if features.get("verified") is False:
        return True
    if features.get("boundary_type") or features.get("obstruction_type"):
        return True
    classification = str(features.get("classification", "")).lower()
    if any(tok in classification for tok in _OBSTRUCTION_TEXT_TOKENS):
        return True
    metrics = features.get("metrics") or {}
    for hint_key in _OBSTRUCTION_METRIC_HINT_KEYS:
        if hint_key in metrics:
            val = metrics[hint_key]
            if val not in (None, False, 0, "", [], {}):
                return True
    return False


def _merge_rule_dicts(
    base: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> Dict[str, Any]:
    """Union two declarative signature_rules dictionaries without duplicates."""
    merged: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, val in extra.items():
        if val is None:
            continue
        if isinstance(val, list):
            existing = merged.get(key)
            if isinstance(existing, list):
                seen = set(existing)
                for item in val:
                    if item not in seen:
                        existing.append(item)
                        seen.add(item)
            else:
                merged[key] = list(val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


@dataclass
class InvariantRecord:
    """Extensible record for a single mathematical/structural invariant in the taxonomy."""

    invariant_id: str
    name: str
    status: str = "PROVISIONAL"
    family: str = "general"
    description: str = ""
    mathematical_form: str = ""
    signature_rules: Dict[str, Any] = field(default_factory=dict)
    matcher: Optional[MatcherFn] = field(default=None, repr=False, compare=False)
    tags: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    parent_id: Optional[str] = None
    merged_from: List[str] = field(default_factory=list)
    split_into: List[str] = field(default_factory=list)
    archived: bool = False
    observation_count: int = 0
    exemplars: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.invariant_id = str(self.invariant_id).strip()
        if not self.invariant_id:
            raise ValueError("invariant_id must be a non-empty string.")
        self.status = _validate_status(self.status)
        self.name = str(self.name or self.invariant_id)
        self.family = str(self.family or "general")
        self.signature_rules = dict(self.signature_rules)
        self.tags = list(dict.fromkeys(str(t) for t in self.tags))
        self.aliases = list(dict.fromkeys(str(a) for a in self.aliases))

    def matches(
        self,
        result: Any,
        spec: Optional[Mapping[str, Any]] = None,
        *,
        _features: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Check whether `(result, spec)` matches this invariant's matcher or declarative rules."""
        if self.archived:
            return False

        if self.matcher is not None:
            try:
                if bool(self.matcher(result, spec)):
                    return True
            except Exception:
                # Never let a user-supplied predicate crash taxonomy classification.
                pass

        rules = self.signature_rules
        if not rules:
            return False

        feat = _features if _features is not None else _extract_telemetry_features(result, spec)

        # Optional perspective/domain guard if specified with require_all
        persp_filter = rules.get("perspectives")
        if persp_filter:
            allowed_p = {str(p).lower() for p in persp_filter}
            if feat["perspective"].lower() not in allowed_p:
                return False

        # Exact telemetry fingerprint match (used by auto-minted provisional signatures)
        fps = rules.get("telemetry_fingerprints")
        if isinstance(fps, list) and feat["telemetry_fingerprint"] in fps:
            return True
        fp_single = rules.get("telemetry_fingerprint")
        if fp_single and feat["telemetry_fingerprint"] == fp_single:
            return True

        # Boundary / obstruction type matches
        btype = feat["boundary_type"].upper()
        otype = feat["obstruction_type"].upper()
        cls_u = feat["classification"].upper()
        text_blob = feat["text_blob"]
        metrics = feat["metrics"]

        btypes = [str(x).upper() for x in rules.get("boundary_types", ())]
        if btype and any(b == btype or b in btype for b in btypes):
            return True

        otypes = [str(x).upper() for x in rules.get("obstruction_types", ())]
        if otype and any(o == otype or o in otype for o in otypes):
            return True

        cls_rules = [str(x).upper() for x in rules.get("classifications", ())]
        if cls_u and any(c == cls_u or c in cls_u for c in cls_rules):
            return True

        mkeys = [str(k) for k in rules.get("metric_keys", ())]
        if mkeys and any(k in metrics and metrics[k] not in (None, False, 0, "", [], {}) for k in mkeys):
            return True

        keywords = [str(k).lower() for k in rules.get("keywords", ())]
        if keywords and any(kw in text_blob for kw in keywords):
            return True

        return False

    def record_observation(
        self,
        features: Mapping[str, Any],
        *,
        max_exemplars: int = 5,
    ) -> None:
        """Increment observation count and keep a bounded exemplar telemetry snapshot."""
        self.observation_count += 1
        snap = {
            "perspective": features.get("perspective", ""),
            "domain": features.get("domain", ""),
            "status": features.get("status", ""),
            "classification": features.get("classification", ""),
            "boundary_type": features.get("boundary_type", ""),
            "obstruction_type": features.get("obstruction_type", ""),
            "telemetry_fingerprint": features.get("telemetry_fingerprint", ""),
        }
        if snap not in self.exemplars:
            self.exemplars.append(snap)
            if len(self.exemplars) > max_exemplars:
                self.exemplars = self.exemplars[-max_exemplars:]

    def to_tag(self) -> Dict[str, Any]:
        """Compact, JSON-serializable invariant tag for attaching onto PerspectiveResult.metrics."""
        return {
            "invariant_id": self.invariant_id,
            "name": self.name,
            "status": self.status,
            "family": self.family,
            "mathematical_form": self.mathematical_form,
        }

    def to_dict(self, *, include_history: bool = False) -> Dict[str, Any]:
        """Serialize record metadata and declarative rules to a plain dict."""
        data: Dict[str, Any] = {
            "invariant_id": self.invariant_id,
            "name": self.name,
            "status": self.status,
            "family": self.family,
            "description": self.description,
            "mathematical_form": self.mathematical_form,
            "signature_rules": copy.deepcopy(self.signature_rules),
            "tags": list(self.tags),
            "aliases": list(self.aliases),
            "parent_id": self.parent_id,
            "merged_from": list(self.merged_from),
            "split_into": list(self.split_into),
            "archived": self.archived,
            "observation_count": self.observation_count,
            "exemplars": copy.deepcopy(self.exemplars),
            "metadata": copy.deepcopy(self.metadata),
        }
        if include_history:
            data["history"] = copy.deepcopy(self.history)
        return data

    def clone(self) -> "InvariantRecord":
        """Create an independent copy preserving the matcher callable reference."""
        matcher_ref = self.matcher
        cloned = InvariantRecord(
            invariant_id=self.invariant_id,
            name=self.name,
            status=self.status,
            family=self.family,
            description=self.description,
            mathematical_form=self.mathematical_form,
            signature_rules=copy.deepcopy(self.signature_rules),
            matcher=matcher_ref,
            tags=list(self.tags),
            aliases=list(self.aliases),
            parent_id=self.parent_id,
            merged_from=list(self.merged_from),
            split_into=list(self.split_into),
            archived=self.archived,
            observation_count=self.observation_count,
            exemplars=copy.deepcopy(self.exemplars),
            metadata=copy.deepcopy(self.metadata),
            history=copy.deepcopy(self.history),
        )
        return cloned


class InvariantTaxonomy:
    """Open-ended, non-capped registry of structural invariants and obstruction signatures."""

    def __init__(self, initial_records: Optional[Iterable[InvariantRecord]] = None) -> None:
        self._records: Dict[str, InvariantRecord] = {}
        self._aliases: Dict[str, str] = {}
        if initial_records is not None:
            for rec in initial_records:
                self.register(rec)

    def __len__(self) -> int:
        return sum(1 for rec in self._records.values() if not rec.archived)

    def __contains__(self, invariant_id: object) -> bool:
        if not isinstance(invariant_id, str):
            return False
        return invariant_id in self._records or invariant_id in self._aliases

    def __iter__(self) -> Iterator[InvariantRecord]:
        return (rec for rec in self._records.values() if not rec.archived)

    def resolve_id(self, invariant_id: str) -> str:
        """Follow alias redirects (e.g., after merges) to the canonical invariant_id."""
        cur = str(invariant_id)
        visited: Set[str] = set()
        while cur in self._aliases and cur not in visited:
            visited.add(cur)
            cur = self._aliases[cur]
        return cur

    def get(
        self,
        invariant_id: str,
        *,
        follow_aliases: bool = True,
    ) -> Optional[InvariantRecord]:
        """Retrieve an invariant record by ID (following merge aliases by default)."""
        key = self.resolve_id(invariant_id) if follow_aliases else str(invariant_id)
        return self._records.get(key)

    def list_invariants(
        self,
        *,
        status: Optional[str] = None,
        family: Optional[str] = None,
        include_archived: bool = False,
    ) -> List[InvariantRecord]:
        """List registered invariants with optional status/family filtering."""
        norm_status = _validate_status(status) if status is not None else None
        out: List[InvariantRecord] = []
        for rec in self._records.values():
            if not include_archived and rec.archived:
                continue
            if norm_status is not None and rec.status != norm_status:
                continue
            if family is not None and rec.family != family:
                continue
            out.append(rec)
        return out

    def register(
        self,
        record_or_id: Union[InvariantRecord, str],
        *,
        name: Optional[str] = None,
        status: str = "PROVISIONAL",
        family: str = "general",
        description: str = "",
        mathematical_form: str = "",
        signature_rules: Optional[Mapping[str, Any]] = None,
        matcher: Optional[MatcherFn] = None,
        tags: Optional[Sequence[str]] = None,
        aliases: Optional[Sequence[str]] = None,
        parent_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        overwrite: bool = False,
        note: str = "",
    ) -> InvariantRecord:
        """Dynamically register a new invariant (either an InvariantRecord or field kwargs)."""
        if isinstance(record_or_id, InvariantRecord):
            rec = record_or_id
        else:
            rec = InvariantRecord(
                invariant_id=str(record_or_id),
                name=name or str(record_or_id),
                status=status,
                family=family,
                description=description,
                mathematical_form=mathematical_form,
                signature_rules=dict(signature_rules) if signature_rules else {},
                matcher=matcher,
                tags=list(tags) if tags else [],
                aliases=list(aliases) if aliases else [],
                parent_id=parent_id,
                metadata=dict(metadata) if metadata else {},
            )

        if rec.invariant_id in self._records and not overwrite:
            raise ValueError(
                f"Invariant {rec.invariant_id!r} is already registered; "
                "use refine() or pass overwrite=True."
            )

        rec.history.append(
            {
                "op": "register",
                "timestamp": time.time(),
                "status": rec.status,
                "note": note,
            }
        )
        self._records[rec.invariant_id] = rec
        for alias in rec.aliases:
            if alias != rec.invariant_id:
                self._aliases[alias] = rec.invariant_id
        return rec

    def refine(
        self,
        invariant_id: str,
        *,
        name: Optional[str] = None,
        status: Optional[str] = None,
        family: Optional[str] = None,
        description: Optional[str] = None,
        mathematical_form: Optional[str] = None,
        signature_rules: Optional[Mapping[str, Any]] = None,
        merge_signature_rules: bool = True,
        matcher: Any = ...,
        add_tags: Optional[Sequence[str]] = None,
        remove_tags: Optional[Sequence[str]] = None,
        add_aliases: Optional[Sequence[str]] = None,
        metadata_updates: Optional[Mapping[str, Any]] = None,
        note: str = "",
    ) -> InvariantRecord:
        """Dynamically refine an existing invariant (status promotion, rules, description, etc.)."""
        rec = self.get(invariant_id)
        if rec is None:
            raise KeyError(f"Unknown invariant_id: {invariant_id!r}")

        changes: Dict[str, Any] = {}
        if name is not None:
            rec.name = str(name)
            changes["name"] = rec.name
        if status is not None:
            old_status = rec.status
            rec.status = _validate_status(status)
            changes["status"] = f"{old_status}->{rec.status}"
        if family is not None:
            rec.family = str(family)
            changes["family"] = rec.family
        if description is not None:
            rec.description = str(description)
            changes["description"] = True
        if mathematical_form is not None:
            rec.mathematical_form = str(mathematical_form)
            changes["mathematical_form"] = rec.mathematical_form
        if signature_rules is not None:
            if merge_signature_rules:
                rec.signature_rules = _merge_rule_dicts(rec.signature_rules, signature_rules)
            else:
                rec.signature_rules = copy.deepcopy(dict(signature_rules))
            changes["signature_rules"] = True
        if matcher is not ...:
            rec.matcher = matcher
            changes["matcher"] = matcher is not None
        if add_tags:
            for t in add_tags:
                ts = str(t)
                if ts not in rec.tags:
                    rec.tags.append(ts)
            changes["add_tags"] = list(add_tags)
        if remove_tags:
            rem = {str(t) for t in remove_tags}
            rec.tags = [t for t in rec.tags if t not in rem]
            changes["remove_tags"] = list(remove_tags)
        if add_aliases:
            for a in add_aliases:
                astr = str(a)
                if astr != rec.invariant_id and astr not in rec.aliases:
                    rec.aliases.append(astr)
                    self._aliases[astr] = rec.invariant_id
            changes["add_aliases"] = list(add_aliases)
        if metadata_updates:
            rec.metadata.update(dict(metadata_updates))
            changes["metadata_keys"] = sorted(str(k) for k in metadata_updates.keys())

        rec.history.append(
            {
                "op": "refine",
                "timestamp": time.time(),
                "changes": changes,
                "note": note,
            }
        )
        return rec

    def merge(
        self,
        source_ids: Sequence[str],
        target_id: str,
        *,
        name: Optional[str] = None,
        status: Optional[str] = None,
        family: Optional[str] = None,
        description: Optional[str] = None,
        mathematical_form: Optional[str] = None,
        signature_rules: Optional[Mapping[str, Any]] = None,
        matcher: Optional[MatcherFn] = None,
        archive_sources: bool = True,
        note: str = "",
    ) -> InvariantRecord:
        """Merge two or more invariant records into a single canonical target record."""
        if len(source_ids) < 2:
            raise ValueError("merge() requires at least 2 source_ids.")

        sources: List[InvariantRecord] = []
        seen_ids: Set[str] = set()
        for sid in source_ids:
            rec = self.get(sid)
            if rec is None:
                raise KeyError(f"Unknown source invariant_id: {sid!r}")
            if rec.invariant_id not in seen_ids:
                sources.append(rec)
                seen_ids.add(rec.invariant_id)

        if len(sources) < 2:
            raise ValueError("merge() requires at least 2 distinct source invariants.")

        # Aggregate rules, tags, aliases, observations, exemplars, and matchers
        combined_rules: Dict[str, Any] = {}
        combined_tags: List[str] = []
        combined_aliases: List[str] = []
        combined_exemplars: List[Dict[str, Any]] = []
        combined_metadata: Dict[str, Any] = {}
        total_obs = 0
        source_matchers: List[MatcherFn] = []

        for src in sources:
            combined_rules = _merge_rule_dicts(combined_rules, src.signature_rules)
            for t in src.tags:
                if t not in combined_tags:
                    combined_tags.append(t)
            for a in src.aliases:
                if a != target_id and a not in combined_aliases:
                    combined_aliases.append(a)
            if src.invariant_id != target_id and src.invariant_id not in combined_aliases:
                combined_aliases.append(src.invariant_id)
            for ex in src.exemplars:
                if ex not in combined_exemplars:
                    combined_exemplars.append(copy.deepcopy(ex))
            combined_metadata.update(copy.deepcopy(src.metadata))
            total_obs += src.observation_count
            if src.matcher is not None:
                source_matchers.append(src.matcher)

        if signature_rules is not None:
            combined_rules = _merge_rule_dicts(combined_rules, signature_rules)

        if matcher is None and source_matchers:
            captured = tuple(source_matchers)

            def _combined_matcher(res: Any, sp: Optional[Mapping[str, Any]]) -> bool:
                return any(fn(res, sp) for fn in captured)

            final_matcher: Optional[MatcherFn] = _combined_matcher
        else:
            final_matcher = matcher

        best_status = (
            _validate_status(status)
            if status is not None
            else max((s.status for s in sources), key=lambda st: _STATUS_RANK[st])
        )
        chosen_name = name or " + ".join(s.name for s in sources)
        chosen_family = family or sources[0].family
        chosen_desc = description or " | ".join(
            s.description for s in sources if s.description
        )
        chosen_math = mathematical_form or " ; ".join(
            s.mathematical_form for s in sources if s.mathematical_form
        )
        merged_from_ids = [s.invariant_id for s in sources if s.invariant_id != target_id]

        target = InvariantRecord(
            invariant_id=target_id,
            name=chosen_name,
            status=best_status,
            family=chosen_family,
            description=chosen_desc,
            mathematical_form=chosen_math,
            signature_rules=combined_rules,
            matcher=final_matcher,
            tags=combined_tags,
            aliases=combined_aliases,
            merged_from=merged_from_ids,
            archived=False,
            observation_count=total_obs,
            exemplars=combined_exemplars[-5:],
            metadata=combined_metadata,
        )
        target.history.append(
            {
                "op": "merge",
                "timestamp": time.time(),
                "merged_from": [s.invariant_id for s in sources],
                "note": note,
            }
        )

        # Archive superseded sources and redirect aliases to target_id
        for src in sources:
            if src.invariant_id != target_id:
                if archive_sources:
                    src.archived = True
                src.history.append(
                    {
                        "op": "merged_into",
                        "timestamp": time.time(),
                        "target_id": target_id,
                        "note": note,
                    }
                )
                self._aliases[src.invariant_id] = target_id
                for a in src.aliases:
                    if a != target_id:
                        self._aliases[a] = target_id

        self._records[target_id] = target
        return target

    def split(
        self,
        source_id: str,
        children: Sequence[Union[InvariantRecord, Mapping[str, Any]]],
        *,
        archive_source: bool = True,
        note: str = "",
    ) -> List[InvariantRecord]:
        """Split a broad invariant record into 2+ specialized child invariant records."""
        source = self.get(source_id)
        if source is None:
            raise KeyError(f"Unknown source invariant_id: {source_id!r}")
        if len(children) < 2:
            raise ValueError("split() requires at least 2 child invariant definitions.")

        created: List[InvariantRecord] = []
        for child_spec in children:
            if isinstance(child_spec, InvariantRecord):
                child = child_spec
                if child.parent_id is None:
                    child.parent_id = source.invariant_id
            else:
                cid = str(child_spec["invariant_id"])
                child = InvariantRecord(
                    invariant_id=cid,
                    name=str(child_spec.get("name", cid)),
                    status=str(child_spec.get("status", source.status)),
                    family=str(child_spec.get("family", source.family)),
                    description=str(child_spec.get("description", source.description)),
                    mathematical_form=str(
                        child_spec.get("mathematical_form", source.mathematical_form)
                    ),
                    signature_rules=dict(child_spec.get("signature_rules", {})),
                    matcher=child_spec.get("matcher"),
                    tags=list(child_spec.get("tags", source.tags)),
                    aliases=list(child_spec.get("aliases", [])),
                    parent_id=source.invariant_id,
                    metadata=dict(child_spec.get("metadata", {})),
                )

            if child.invariant_id in self._records:
                raise ValueError(
                    f"Cannot split into already-registered invariant_id {child.invariant_id!r}."
                )
            child.history.append(
                {
                    "op": "split_child",
                    "timestamp": time.time(),
                    "parent_id": source.invariant_id,
                    "note": note,
                }
            )
            self._records[child.invariant_id] = child
            created.append(child)

        child_ids = [c.invariant_id for c in created]
        source.split_into.extend(cid for cid in child_ids if cid not in source.split_into)
        if archive_source:
            source.archived = True
        source.history.append(
            {
                "op": "split",
                "timestamp": time.time(),
                "split_into": child_ids,
                "archive_source": archive_source,
                "note": note,
            }
        )
        return created

    def _mint_provisional_invariant(
        self,
        features: Mapping[str, Any],
    ) -> InvariantRecord:
        """Auto-mint a deterministic PROVISIONAL invariant for an unrecognized obstruction."""
        fp = str(features["telemetry_fingerprint"])
        label_src = (
            features.get("obstruction_type")
            or features.get("boundary_type")
            or features.get("classification")
            or features.get("perspective")
            or "obstruction"
        )
        slug = _slugify(str(label_src))
        inv_id = f"provisional_{slug}_{fp[:8]}"

        # Guard against rare collision
        suffix = 1
        base_id = inv_id
        while inv_id in self._records:
            inv_id = f"{base_id}_{suffix}"
            suffix += 1

        rules: Dict[str, Any] = {
            "telemetry_fingerprints": [fp],
        }
        if features.get("obstruction_type"):
            rules["obstruction_types"] = [str(features["obstruction_type"])]
        if features.get("boundary_type"):
            rules["boundary_types"] = [str(features["boundary_type"])]
        if features.get("classification") and features["classification"].upper() not in {
            "OBSTRUCTED",
            "UNSAT",
            "UNKNOWN",
            "FAILED",
        }:
            rules["classifications"] = [str(features["classification"])]

        domain = str(features.get("domain", "unknown")).lower()
        name = f"Provisional Obstruction ({label_src}) [{fp[:8]}]"
        desc = (
            f"Auto-minted provisional invariant for unrecognized obstruction telemetry "
            f"(perspective={features.get('perspective') or 'unknown'}, domain={domain}, "
            f"status={features.get('status')}, classification={features.get('classification') or 'none'}, "
            f"fingerprint={fp})."
        )
        rec = InvariantRecord(
            invariant_id=inv_id,
            name=name,
            status="PROVISIONAL",
            family=f"provisional_{domain}",
            description=desc,
            mathematical_form=f"Unclassified obstruction signature fp={fp}",
            signature_rules=rules,
            tags=["auto_minted", "provisional_obstruction", domain],
            metadata={
                "auto_minted": True,
                "telemetry_fingerprint": fp,
                "structural_metric_keys": list(features.get("structural_metric_keys", [])),
            },
        )
        rec.history.append(
            {
                "op": "auto_mint",
                "timestamp": time.time(),
                "telemetry_fingerprint": fp,
            }
        )
        self._records[rec.invariant_id] = rec
        return rec

    def classify_or_hypothesize(
        self,
        result: Any,
        spec: Optional[Mapping[str, Any]] = None,
        *,
        attach: bool = True,
        auto_mint: bool = True,
    ) -> List[InvariantRecord]:
        """Match existing invariants or auto-mint a PROVISIONAL invariant on novel obstructions.

        Parameters
        ----------
        result:
            A `PerspectiveResult` instance or telemetry mapping.
        spec:
            Optional problem specification mapping.
        attach:
            If True, attaches compact invariant tags (`invariants` and `invariant_ids`)
            onto `result.metrics` (for `PerspectiveResult`) or `result` (for mutable dicts).
        auto_mint:
            If True and no existing invariant matches an obstruction telemetry pattern,
            automatically mints and registers a new PROVISIONAL invariant signature.

        Returns
        -------
        List[InvariantRecord]
            Matched existing invariants, or `[minted_record]` if a new provisional
            invariant was minted, or `[]` if no obstruction/invariant applies.
        """
        features = _extract_telemetry_features(result, spec)
        matched: List[InvariantRecord] = []

        for rec in self._records.values():
            if rec.archived:
                continue
            if rec.matches(result, spec, _features=features):
                rec.record_observation(features)
                matched.append(rec)

        if not matched and auto_mint and _is_obstruction_telemetry(features):
            minted = self._mint_provisional_invariant(features)
            minted.record_observation(features)
            matched.append(minted)

        if attach:
            tags = [r.to_tag() for r in matched]
            ids = [r.invariant_id for r in matched]
            if isinstance(result, dict):
                if isinstance(result.get("metrics"), dict):
                    result["metrics"]["invariants"] = tags
                    result["metrics"]["invariant_ids"] = ids
                else:
                    result["invariants"] = tags
                    result["invariant_ids"] = ids
            else:
                metrics = getattr(result, "metrics", None)
                if isinstance(metrics, dict):
                    metrics["invariants"] = tags
                    metrics["invariant_ids"] = ids

        return matched

    def summary(self) -> Dict[str, Any]:
        """Return a concise registry summary grouped by status and family."""
        by_status: Dict[str, int] = {s: 0 for s in sorted(VALID_INVARIANT_STATUSES)}
        by_family: Dict[str, int] = {}
        active_ids: List[str] = []
        archived_ids: List[str] = []
        for rec in self._records.values():
            if rec.archived:
                archived_ids.append(rec.invariant_id)
                continue
            active_ids.append(rec.invariant_id)
            by_status[rec.status] = by_status.get(rec.status, 0) + 1
            by_family[rec.family] = by_family.get(rec.family, 0) + 1
        return {
            "active_count": len(active_ids),
            "archived_count": len(archived_ids),
            "by_status": by_status,
            "by_family": by_family,
            "active_ids": active_ids,
            "archived_ids": archived_ids,
            "aliases": dict(self._aliases),
        }

    def to_dict(self, *, include_history: bool = False) -> Dict[str, Any]:
        """Export the full taxonomy state as a JSON-serializable dictionary."""
        return {
            "records": [
                rec.to_dict(include_history=include_history)
                for rec in self._records.values()
            ],
            "aliases": dict(self._aliases),
        }

    def clone(self) -> "InvariantTaxonomy":
        """Create an isolated deep copy of this taxonomy."""
        cloned = InvariantTaxonomy()
        for inv_id, rec in self._records.items():
            cloned._records[inv_id] = rec.clone()
        cloned._aliases = dict(self._aliases)
        return cloned


# =============================================================================
# Seeded Initial Families (Extensible, Non-Capped)
# =============================================================================

def _match_codimension_boundary_lift(
    result: Any,
    spec: Optional[Mapping[str, Any]],
) -> bool:
    feat = _extract_telemetry_features(result, spec)
    m = feat["metrics"]
    if feat["lift_transform"]:
        return True
    cls_u = feat["classification"].upper()
    if cls_u.startswith("BOUNDARY_LIFT_") and cls_u.endswith("_SAT"):
        return True
    if (
        isinstance(m.get("lifted_n_vars"), int)
        and isinstance(m.get("original_n_vars"), int)
        and m["lifted_n_vars"] > m["original_n_vars"]
    ):
        return True
    return False


def _match_cardinality_hall(
    result: Any,
    spec: Optional[Mapping[str, Any]],
) -> bool:
    feat = _extract_telemetry_features(result, spec)
    m = feat["metrics"]
    if isinstance(m.get("deficiency"), (int, float)) and m["deficiency"] > 0:
        if (
            "hall" in feat["text_blob"]
            or "capacity" in feat["text_blob"]
            or "pigeon" in feat["text_blob"]
            or "demand_clause_ids" in m
            or feat["boundary_type"].upper() == "CARDINALITY_HALL_DEFICIENCY"
        ):
            return True
    return False


def build_default_invariant_taxonomy() -> InvariantTaxonomy:
    """Construct the initial seeded InvariantTaxonomy with observed AlgoSolve families."""
    taxonomy = InvariantTaxonomy()

    # 1. Homological coboundary H^1 != 0
    taxonomy.register(
        InvariantRecord(
            invariant_id="homological_coboundary_h1",
            name="Homological Coboundary H^1 != 0",
            status="CERTIFIED",
            family="cohomological",
            description=(
                "Non-trivial first cohomology / Fredholm dual 1-cocycle parity obstruction "
                "(e.g., odd-charge Tseitin XOR cycles summing to 0 = 1 mod 2)."
            ),
            mathematical_form="H^1(G; F_2) != 0 (odd-parity 1-cocycle coboundary defect)",
            signature_rules={
                "boundary_types": ["GF2_PARITY_CYCLE"],
                "obstruction_types": ["GF2_PARITY_CYCLE"],
                "classifications": [
                    "GF2_PARITY_CYCLE",
                    "BOUNDARY_LIFT_GF2_GAUGE_SAT",
                    "COBOUNDARY_H1",
                ],
                "metric_keys": [
                    "cycle_length_xors",
                    "h1_coboundary_defect",
                    "fredholm_h1_cocycle",
                ],
                "keywords": ["1-cocycle", "coboundary", "h^1 != 0", "fredholm h1"],
            },
            tags=["gf2", "parity", "cohomology", "tseitin", "certified"],
        ),
        note="Seeded initial certified family",
    )

    # 2. Cardinality Hall-deficiency
    taxonomy.register(
        InvariantRecord(
            invariant_id="cardinality_hall_deficiency",
            name="Cardinality Hall-Deficiency Bottleneck",
            status="CERTIFIED",
            family="combinatorial_cardinality",
            description=(
                "Bipartite demand-vs-capacity counting obstruction where a subset S of "
                "AtLeast1 demand clauses exceeds available AtMost1 capacity slots (PHP/Hall)."
            ),
            mathematical_form="exists S: |N(S)| < |S| with deficiency d = |S| - |N(S)| > 0",
            signature_rules={
                "boundary_types": ["CARDINALITY_HALL_DEFICIENCY"],
                "obstruction_types": ["CARDINALITY_HALL_DEFICIENCY"],
                "classifications": [
                    "CARDINALITY_HALL_DEFICIENCY",
                    "BOUNDARY_LIFT_CAPACITY_SAT",
                ],
                "keywords": ["hall-deficiency", "hall deficiency", "pigeonhole"],
            },
            matcher=_match_cardinality_hall,
            tags=["hall", "cardinality", "pigeonhole", "capacity", "certified"],
        ),
        note="Seeded initial certified family",
    )

    # 3. Symmetry-quotient fixed-point collapse
    taxonomy.register(
        InvariantRecord(
            invariant_id="symmetry_quotient_fixed_point_collapse",
            name="Symmetry-Quotient Fixed-Point Collapse",
            status="CERTIFIED",
            family="symmetry_quotient",
            description=(
                "Automorphism group quotient / symmetry-breaking predicate (SBP) collapse "
                "reducing orbits to fixed-point unit deductions or UNSAT quotient cores."
            ),
            mathematical_form="F / Aut(F) collapses via orbit fixed-points / lex-leader SBP",
            signature_rules={
                "boundary_types": ["SYMMETRY_QUOTIENT_COLLAPSE"],
                "obstruction_types": ["SYMMETRY_QUOTIENT_COLLAPSE"],
                "classifications": [
                    "SYMMETRY_SBP_UNIT_UNSAT",
                    "SYMMETRY_ORBIT_COLLAPSED_UNSAT",
                    "SYMMETRY_ORBIT_COLLAPSED_SAT",
                    "SYMMETRY_DEDUCTIONS_EXPORTED",
                    "FIXED_POINT_COLLAPSE",
                ],
                "metric_keys": [
                    "orbit_collapse",
                    "fixed_point_collapse",
                    "sbp_clauses",
                    "automorphism_generators",
                ],
                "keywords": ["symmetry quotient", "fixed-point collapse", "orbit collapsed"],
            },
            tags=["symmetry", "automorphism", "quotient", "sbp", "certified"],
        ),
        note="Seeded initial certified family",
    )

    # 4. Dual / Nullstellensatz certificate existence
    taxonomy.register(
        InvariantRecord(
            invariant_id="dual_nullstellensatz_certificate",
            name="Dual / Nullstellensatz Certificate Existence",
            status="CERTIFIED",
            family="algebraic_dual",
            description=(
                "Algebraic dual refutation via Hilbert Nullstellensatz polynomial combination "
                "or Macaulay / F_2 syzygy certificate proving 1 in <f_1, ..., f_m>."
            ),
            mathematical_form="exists {g_i}: sum_i g_i f_i = 1 in F[x] / I (degree-d dual certificate)",
            signature_rules={
                "boundary_types": ["ALGEBRAIC_SYZYGY_F2", "NULLSTELLENSATZ_UNSAT"],
                "obstruction_types": ["ALGEBRAIC_SYZYGY_F2", "NULLSTELLENSATZ_UNSAT"],
                "classifications": [
                    "NULLA_FP_NULLSTELLENSATZ_UNSAT",
                    "NULLA_FP_CLIQUE_OBSTRUCTION",
                    "ALGEBRAIC_SYZYGY_F2",
                    "DUAL_CERTIFICATE",
                ],
                "metric_keys": [
                    "nullstellensatz_degree",
                    "certificate_degree",
                    "syzygy_degree",
                    "dual_certificate",
                ],
                "keywords": ["nullstellensatz", "algebraic syzygy", "dual certificate"],
            },
            tags=["nullstellensatz", "macaulay", "syzygy", "algebraic_dual", "certified"],
        ),
        note="Seeded initial certified family",
    )

    # 5. Codimension-k minimal boundary lift
    taxonomy.register(
        InvariantRecord(
            invariant_id="codimension_k_minimal_boundary_lift",
            name="Codimension-k Minimal Boundary Lift",
            status="CERTIFIED",
            family="geometric_boundary_lift",
            description=(
                "Constructive minimum-codimension lift (k >= 1 capacity slots, chromatic "
                "colors, parity-gauge variables, or MCS slack guards) crossing an UNSAT "
                "boundary to a verified SAT solution while preserving original structure."
            ),
            mathematical_form="exists lift L_k (codim = k >= 1): F UNSAT -> L_k(F) SAT (verified)",
            signature_rules={
                "boundary_types": [
                    "CHROMATIC_ONEHOT_LIMIT",
                    "BACKBONE_CONTRADICTION_BOUNDARY",
                ],
                "classifications": [
                    "BOUNDARY_LIFT_CHROMATIC_SAT",
                    "BOUNDARY_LIFT_CAPACITY_SAT",
                    "BOUNDARY_LIFT_GF2_GAUGE_SAT",
                    "BOUNDARY_LIFT_LARGE_SLACK_SAT",
                ],
                "metric_keys": ["lift_transform"],
                "keywords": ["boundary lift", "codimension", "capacity_slot_lift", "chromatic_dimension_lift", "gauge_slack_lift"],
            },
            matcher=_match_codimension_boundary_lift,
            tags=["boundary_lift", "codimension", "constructive", "perspective18", "certified"],
        ),
        note="Seeded initial certified family",
    )

    # 6. Provisional radial / spherical shell obstruction
    taxonomy.register(
        InvariantRecord(
            invariant_id="radial_spherical_shell_obstruction",
            name="Radial / Spherical Shell Obstruction",
            status="PROVISIONAL",
            family="geometric_spectral",
            description=(
                "Provisional geometric obstruction arising on concentric radial or spherical "
                "shells (e.g., unit-distance / Hadwiger-Nelson chromatic shells, antipodal "
                "spherical codes, or frustrated shell-coupled spin/Bloch manifolds)."
            ),
            mathematical_form="Obstruction localized on S^{d-1}(R) radial/spherical shell geometry",
            signature_rules={
                "boundary_types": [
                    "RADIAL_SHELL_OBSTRUCTION",
                    "SPHERICAL_SHELL_OBSTRUCTION",
                ],
                "obstruction_types": [
                    "RADIAL_SHELL_OBSTRUCTION",
                    "SPHERICAL_SHELL_OBSTRUCTION",
                ],
                "classifications": [
                    "RADIAL_SHELL_OBSTRUCTION",
                    "SPHERICAL_SHELL_OBSTRUCTION",
                ],
                "metric_keys": [
                    "shell_radius",
                    "radial_shell_index",
                    "spherical_shell_defect",
                    "shell_obstruction",
                ],
                "keywords": [
                    "radial shell",
                    "spherical shell",
                    "radial_shell",
                    "spherical_shell",
                    "hadwiger_nelson",
                    "hadwiger-nelson",
                    "unit-distance",
                    "unit_distance",
                    "antipodal shell",
                ],
            },
            tags=["radial", "spherical", "shell", "geometric", "provisional"],
        ),
        note="Seeded provisional geometric shell family",
    )

    return taxonomy


DEFAULT_INVARIANT_TAXONOMY: InvariantTaxonomy = build_default_invariant_taxonomy()


def classify_or_hypothesize(
    result: Any,
    spec: Optional[Mapping[str, Any]] = None,
    *,
    taxonomy: Optional[InvariantTaxonomy] = None,
    attach: bool = True,
    auto_mint: bool = True,
) -> List[InvariantRecord]:
    """Convenience wrapper around `InvariantTaxonomy.classify_or_hypothesize`."""
    tax = taxonomy if taxonomy is not None else DEFAULT_INVARIANT_TAXONOMY
    return tax.classify_or_hypothesize(
        result,
        spec,
        attach=attach,
        auto_mint=auto_mint,
    )


def tag_result_invariants(
    result: Any,
    spec: Optional[Mapping[str, Any]] = None,
    *,
    taxonomy: Optional[InvariantTaxonomy] = None,
    auto_mint: bool = True,
) -> Any:
    """Lightweight hook: classify/hypothesize invariants, attach to `result`, and return `result`."""
    tax = taxonomy if taxonomy is not None else DEFAULT_INVARIANT_TAXONOMY
    tax.classify_or_hypothesize(
        result,
        spec,
        attach=True,
        auto_mint=auto_mint,
    )
    return result


__all__ = [
    "VALID_INVARIANT_STATUSES",
    "InvariantRecord",
    "InvariantTaxonomy",
    "DEFAULT_INVARIANT_TAXONOMY",
    "build_default_invariant_taxonomy",
    "classify_or_hypothesize",
    "tag_result_invariants",
]
