"""Versioned Dot research-response protocol (task 2.3).

One JSON object per Dot decision turn::

    {"schema_version": 1, "cycle_ref": ..., "turn": ..., 
     "snapshot_digest": ..., "action": "inspect"|"propose"|"finish",
     "reason": ..., "<action>": {...exactly one payload...}}

Validation is strict and all-or-nothing: duplicate keys, non-finite
numbers, unknown fields, a substituted cycle/turn/snapshot, mixed
valid+invalid candidate operations, or any payload that does not match
the single payload implied by ``action`` rejects the WHOLE response.
Free text is never interpreted as an operation: ``propose`` candidates
are re-validated through the stock ``optimizer_contract``
(``validate_candidate`` against the policy bounds and the baseline
profile, then ``apply_changes``), and execution rights are never
derived from the response -- the coordinator (3.1) decides, via
``plan(check_cache=true)`` and the permission re-check, whether a
validated proposal may enqueue.

The caller passes the local ``DecisionPolicy`` (bounds, baseline
profile, opaque reference sets from 2.1). Nothing here imports MCP,
reads files/databases, or touches the network.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field

from manager.optimizer_contract import (
    HEX64,
    ContractError,
    apply_changes,
    profile_digest,
    validate_bounds,
    validate_candidate,
    validate_profile,
)

SCHEMA_VERSION = 1
ACTIONS = ("inspect", "propose", "finish")
INSPECT_KINDS = ("frame", "source", "tag", "result", "coverage")

DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024
DEFAULT_MAX_CANDIDATES = 6
DEFAULT_MAX_INSPECT_LIMIT = 50
_MAX_TEXT = 4000
_MAX_REASON = 2000
_MAX_NAME = 128
_MAX_GROUNDS = 50
_MAX_UNKNOWNS = 50


class ProtocolError(ValueError):
    """The Dot response violates the protocol; reject it whole."""


def _reject_constant(value):
    raise ProtocolError(f"non-finite JSON constant: {value}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ProtocolError("non-finite JSON number")
    return value


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ProtocolError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _exact_keys(value, path, required=(), optional=()):
    if not isinstance(value, dict):
        raise ProtocolError(f"{path}: expected object")
    allowed = set(required) | set(optional)
    missing = [k for k in required if k not in value]
    if missing:
        raise ProtocolError(f"{path}: missing fields: {', '.join(missing)}")
    extra = sorted(str(k) for k in value if k not in allowed)
    if extra:
        raise ProtocolError(f"{path}: unknown fields: {', '.join(extra)}")
    return value


def _string(value, path, *, max_len=_MAX_TEXT, allow_empty=False):
    if not isinstance(value, str) or "\x00" in value:
        raise ProtocolError(f"{path}: expected string")
    if not allow_empty and not value.strip():
        raise ProtocolError(f"{path}: empty string")
    if len(value) > max_len:
        raise ProtocolError(f"{path}: too long (>{max_len})")
    return value


def _integer(value, path, *, minimum=None, maximum=None):
    if type(value) is not int:  # bool is not accepted as int here
        raise ProtocolError(f"{path}: expected integer")
    if minimum is not None and value < minimum:
        raise ProtocolError(f"{path}: below minimum {minimum}")
    if maximum is not None and value > maximum:
        raise ProtocolError(f"{path}: above maximum {maximum}")
    return value


def _ref_set(value, path):
    if isinstance(value, (str, bytes)) or not isinstance(value, (set, frozenset, list, tuple)):
        raise ProtocolError(f"{path}: expected a collection of references")
    refs = frozenset(value)
    for ref in refs:
        if not isinstance(ref, str) or not ref.strip() or "\x00" in ref:
            raise ProtocolError(f"{path}: invalid reference")
    return refs


@dataclass(frozen=True)
class DecisionPolicy:
    """Local policy a Dot response is validated against (passed by 2.1/3.1)."""

    cycle_ref: str
    bounds: dict
    baseline_profile: dict
    inspect_refs: dict = field(default_factory=dict)  # opaque ref -> inspect kind
    control_refs: frozenset = frozenset()
    known_refs: frozenset = frozenset()  # refs allowed in finish.grounds
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    max_inspect_limit: int = DEFAULT_MAX_INSPECT_LIMIT

    def __post_init__(self):
        if not isinstance(self.cycle_ref, str) or not self.cycle_ref.strip():
            raise ProtocolError("policy.cycle_ref: expected non-empty string")
        try:
            object.__setattr__(self, "bounds", validate_bounds(copy.deepcopy(self.bounds)))
            object.__setattr__(self, "baseline_profile", validate_profile(copy.deepcopy(self.baseline_profile)))
        except ContractError as exc:
            raise ProtocolError(f"policy contract invalid: {exc}") from None
        if not isinstance(self.inspect_refs, dict):
            raise ProtocolError("policy.inspect_refs: expected mapping ref->kind")
        inspect_refs = {}
        for ref, kind in self.inspect_refs.items():
            if not isinstance(ref, str) or not ref.strip():
                raise ProtocolError("policy.inspect_refs: invalid reference")
            if kind not in INSPECT_KINDS:
                raise ProtocolError(f"policy.inspect_refs[{ref!r}]: unknown kind")
            inspect_refs[ref] = kind
        object.__setattr__(self, "inspect_refs", inspect_refs)
        object.__setattr__(self, "control_refs", _ref_set(self.control_refs, "policy.control_refs"))
        known = _ref_set(self.known_refs, "policy.known_refs") if self.known_refs else frozenset()
        if not known:
            known = frozenset(inspect_refs) | self.control_refs
        object.__setattr__(self, "known_refs", known)
        for name in ("max_response_bytes", "max_candidates", "max_inspect_limit"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ProtocolError(f"policy.{name}: expected positive integer")

    @classmethod
    def from_mapping(cls, mapping):
        """Build from a plain local policy mapping (strict keys)."""
        allowed = {
            "cycle_ref", "bounds", "baseline_profile", "inspect_refs",
            "control_refs", "known_refs",
            "max_response_bytes", "max_candidates", "max_inspect_limit",
        }
        if not isinstance(mapping, dict):
            raise ProtocolError("policy: expected mapping")
        extra = sorted(str(k) for k in mapping if k not in allowed)
        if extra:
            raise ProtocolError(f"policy: unknown fields: {', '.join(extra)}")
        required = ("cycle_ref", "bounds", "baseline_profile", "inspect_refs", "control_refs")
        missing = [k for k in required if k not in mapping]
        if missing:
            raise ProtocolError(f"policy: missing fields: {', '.join(missing)}")
        return cls(
            cycle_ref=mapping["cycle_ref"],
            bounds=mapping["bounds"],
            baseline_profile=mapping["baseline_profile"],
            inspect_refs=dict(mapping["inspect_refs"]),
            control_refs=mapping["control_refs"],
            known_refs=mapping.get("known_refs") or frozenset(),
            max_response_bytes=mapping.get("max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES),
            max_candidates=mapping.get("max_candidates", DEFAULT_MAX_CANDIDATES),
            max_inspect_limit=mapping.get("max_inspect_limit", DEFAULT_MAX_INSPECT_LIMIT),
        )


@dataclass(frozen=True)
class ValidatedResponse:
    action: str
    cycle_ref: str
    turn: int
    snapshot_digest: str
    reason: str
    payload: dict
    candidate_digests: tuple = ()  # propose only: resulting profile digests, in order


def _parse_json(raw, max_bytes):
    if isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
        if len(data) > max_bytes:
            raise ProtocolError(f"response too large (>{max_bytes} bytes)")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ProtocolError("response is not valid UTF-8") from None
    elif isinstance(raw, str):
        try:
            encoded_len = len(raw.encode("utf-8"))
        except UnicodeEncodeError:
            raise ProtocolError("response contains invalid Unicode (surrogate)") from None
        if encoded_len > max_bytes:
            raise ProtocolError(f"response too large (>{max_bytes} bytes)")
        text = raw
    else:
        raise ProtocolError("response: expected text or bytes")
    try:
        doc = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except ProtocolError:
        raise
    except RecursionError:
        raise ProtocolError("response nesting too deep") from None
    except (json.JSONDecodeError, ValueError) as exc:
        raise ProtocolError(f"response is not valid JSON: {exc}") from None
    _check_depth_and_surrogates(doc)
    return doc


_MAX_DEPTH = 200


def _check_depth_and_surrogates(doc):
    """Iterative scan: reject lone surrogates and extreme nesting.

    Runs before any recursive validator/contract code sees the value, so
    deeply nested or surrogate-bearing input fails as ProtocolError,
    never as RecursionError/UnicodeEncodeError from deeper layers.
    """
    stack = [(doc, 0)]
    while stack:
        value, depth = stack.pop()
        if depth > _MAX_DEPTH:
            raise ProtocolError("response nesting too deep")
        if isinstance(value, str):
            if any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
                raise ProtocolError("response contains invalid Unicode (surrogate)")
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and any(0xD800 <= ord(ch) <= 0xDFFF for ch in key):
                    raise ProtocolError("response contains invalid Unicode (surrogate)")
                stack.append((item, depth + 1))
        elif isinstance(value, (list, tuple)):
            for item in value:
                stack.append((item, depth + 1))


def _validate_inspect(payload, policy):
    _exact_keys(payload, "inspect", ("ref", "kind", "page", "limit"))
    ref = _string(payload["ref"], "inspect.ref", max_len=500)
    kind = _string(payload["kind"], "inspect.kind", max_len=64)
    if kind not in INSPECT_KINDS:
        raise ProtocolError(f"inspect.kind: unknown kind {kind!r}")
    if ref not in policy.inspect_refs:
        raise ProtocolError("inspect.ref: unknown reference")
    if policy.inspect_refs[ref] != kind:
        raise ProtocolError("inspect.kind: does not match the referenced kind")
    page = _integer(payload["page"], "inspect.page", minimum=1)
    limit = _integer(payload["limit"], "inspect.limit", minimum=1, maximum=policy.max_inspect_limit)
    return {"ref": ref, "kind": kind, "page": page, "limit": limit}, ()


def _validate_propose(payload, policy):
    _exact_keys(payload, "propose", ("hypothesis", "control_ref", "expected_effect", "candidates"))
    hypothesis = _string(payload["hypothesis"], "propose.hypothesis")
    expected = _string(payload["expected_effect"], "propose.expected_effect")
    control_ref = _string(payload["control_ref"], "propose.control_ref", max_len=500)
    if control_ref not in policy.control_refs:
        raise ProtocolError("propose.control_ref: unknown reference")
    candidates = payload["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ProtocolError("propose.candidates: expected non-empty list")
    if len(candidates) > policy.max_candidates:
        raise ProtocolError(f"propose.candidates: more than {policy.max_candidates} candidates")
    names = set()
    digests = []
    normalized = []
    for index, candidate in enumerate(candidates):
        path = f"propose.candidates[{index}]"
        _exact_keys(candidate, path, ("name", "changes"))
        name = _string(candidate["name"], f"{path}.name", max_len=_MAX_NAME)
        if name in names:
            raise ProtocolError(f"{path}.name: duplicate candidate name")
        names.add(name)
        try:
            changes = validate_candidate(candidate["changes"], policy.bounds, policy.baseline_profile)
            resulting = apply_changes(policy.baseline_profile, changes)
        except ContractError as exc:
            # All-or-nothing: one bad candidate rejects the whole response.
            raise ProtocolError(f"{path}: invalid candidate operations: {exc}") from None
        dig = profile_digest(resulting)
        if dig in digests:
            raise ProtocolError(f"{path}: duplicate resulting profile")
        digests.append(dig)
        normalized.append({"name": name, "changes": changes})
    return (
        {"hypothesis": hypothesis, "control_ref": control_ref, "expected_effect": expected, "candidates": normalized},
        tuple(digests),
    )


def _validate_finish(payload, policy):
    _exact_keys(payload, "finish", ("conclusion", "grounds", "unknowns"))
    conclusion = _string(payload["conclusion"], "finish.conclusion")
    grounds = payload["grounds"]
    if not isinstance(grounds, list) or not grounds:
        raise ProtocolError("finish.grounds: expected non-empty list")
    if len(grounds) > _MAX_GROUNDS:
        raise ProtocolError(f"finish.grounds: more than {_MAX_GROUNDS} items")
    normalized_grounds = []
    for index, item in enumerate(grounds):
        path = f"finish.grounds[{index}]"
        if isinstance(item, str):
            ref, note = item, ""
        elif isinstance(item, dict):
            _exact_keys(item, path, ("ref",), ("note",))
            ref = _string(item["ref"], f"{path}.ref", max_len=500)
            note = _string(item.get("note", ""), f"{path}.note", max_len=1000, allow_empty=True)
        else:
            raise ProtocolError(f"{path}: expected reference string or object")
        if ref not in policy.known_refs:
            raise ProtocolError(f"{path}.ref: unknown reference")
        normalized_grounds.append({"ref": ref, "note": note})
    unknowns = payload["unknowns"]
    if not isinstance(unknowns, list):
        raise ProtocolError("finish.unknowns: expected list")
    if len(unknowns) > _MAX_UNKNOWNS:
        raise ProtocolError(f"finish.unknowns: more than {_MAX_UNKNOWNS} items")
    normalized_unknowns = [
        _string(item, f"finish.unknowns[{i}]", max_len=1000) for i, item in enumerate(unknowns)
    ]
    return {"conclusion": conclusion, "grounds": normalized_grounds, "unknowns": normalized_unknowns}, ()


_VALIDATORS = {"inspect": _validate_inspect, "propose": _validate_propose, "finish": _validate_finish}


def _parse_response_inner(raw, *, policy, expected_turn, expected_snapshot_digest):
    """Parse and strictly validate one Dot response against ``policy``.

    ``raw`` is the exact result text of the bridge task. Raises
    ``ProtocolError`` on ANY violation (nothing is returned partially).
    """
    if not isinstance(policy, DecisionPolicy):
        policy = DecisionPolicy.from_mapping(policy)
    if type(expected_turn) is not int or expected_turn < 1:
        raise ProtocolError("expected_turn: expected positive integer")
    if not isinstance(expected_snapshot_digest, str) or not HEX64.fullmatch(expected_snapshot_digest):
        raise ProtocolError("expected_snapshot_digest: expected SHA-256 hex")
    doc = _parse_json(raw, policy.max_response_bytes)
    if not isinstance(doc, dict):
        raise ProtocolError("response: expected JSON object")
    action_raw = doc.get("action")
    if action_raw not in ACTIONS:
        raise ProtocolError(f"action: expected one of {', '.join(ACTIONS)}")
    # Exactly the envelope fields plus the single payload matching action.
    _exact_keys(
        doc,
        "response",
        ("schema_version", "cycle_ref", "turn", "snapshot_digest", "action", "reason", action_raw),
    )
    if type(doc["schema_version"]) is not int or doc["schema_version"] != SCHEMA_VERSION:
        raise ProtocolError(f"schema_version: supported version is {SCHEMA_VERSION}")
    cycle_ref = _string(doc["cycle_ref"], "cycle_ref", max_len=500)
    if cycle_ref != policy.cycle_ref:
        raise ProtocolError("cycle_ref: does not match the active cycle")
    turn = _integer(doc["turn"], "turn", minimum=1)
    if turn != expected_turn:
        raise ProtocolError("turn: does not match the expected turn")
    snap = _string(doc["snapshot_digest"], "snapshot_digest", max_len=64)
    if not HEX64.fullmatch(snap):
        raise ProtocolError("snapshot_digest: expected SHA-256 hex")
    if snap != expected_snapshot_digest:
        raise ProtocolError("snapshot_digest: does not match the snapshot sent")
    reason = _string(doc["reason"], "reason", max_len=_MAX_REASON)
    payload, digests = _VALIDATORS[action_raw](doc[action_raw], policy)
    return ValidatedResponse(
        action=action_raw,
        cycle_ref=cycle_ref,
        turn=turn,
        snapshot_digest=snap,
        reason=reason,
        payload=payload,
        candidate_digests=digests,
    )


def parse_response(raw, *, policy, expected_turn, expected_snapshot_digest):
    """Parse and strictly validate one Dot response against ``policy``.

    All structural failures -- including deeply nested JSON, invalid
    Unicode surrogates, wrong scalar types and any recursion inside the
    stock contract validators -- surface as ``ProtocolError``.
    """
    try:
        return _parse_response_inner(
            raw,
            policy=policy,
            expected_turn=expected_turn,
            expected_snapshot_digest=expected_snapshot_digest,
        )
    except RecursionError:
        raise ProtocolError("response nesting too deep") from None
