"""Pod-side compact projection of verified replay rows (task 3.4).

This module runs where the full replay results already exist (the pod /
verified replay pass). It consumes rows in the exact shape the verified
replay consumer yields -- ``index, ref, target, profile, profile_digest,
caption, parity, result`` -- and emits *compact* rows for the laptop-side
operator adapter (``manager.pod_scoring``):

``index, ref, target, profile, profile_digest, general,
parity_commitment, seq``

``general`` is the validated ``merged_tags.general`` tag->score dict of
that result, ``parity_commitment`` is the canonical digest of the row's
stock ``frame_signature`` parity receipt (recomputed here from the full
result with the pure hashing function -- no models, no filters, no
decoding), and ``seq`` chains the row into the actual sequence:
``seq0 = digest(["pod-replay-projection-v1", plan_sha256])`` and each
next ``seq`` is the canonical digest of ``[prev_seq, record]`` where the
record binds index/ref/target/profile/digest, the sorted general items
and the parity commitment. ``finish()`` returns the projection terminal
receipt ``{end, sequence_sha256, rows, by_target}`` binding that plan
and the exact sequence consumed.

This is a projection, not a verification substitute: it assumes the
caller feeds rows from an already verified replay pass and it does not
re-run archive acceptance (task 3.2), stage/profile validation or
filter replay. It imports neither the replay consumer nor any archive
checker, and changing replay/archive code is unnecessary: callers feed
``replay(...)`` output rows to ``ReplayProjector.feed`` (or iterate
``project_stream``) directly. Feed order is the sequence order -- the
chain deliberately makes reordering detectable downstream.
"""
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping

from Scripts.optimizer_parity import frame_signature

SCHEMA = "pod-replay-projection-v1"
_ROW_KEYS = {"index", "ref", "target", "profile", "profile_digest",
             "caption", "parity", "result"}
# Strict production rows are exactly what wdv3_server.replay.replay()
# yields: the 8 compact-contract keys plus three receipt fields that
# must be verified, never silently dropped.
_REPLAY_ROW_KEYS = _ROW_KEYS | {"weights_sha256", "filter_version",
                                "model_calls"}
_FACT_KEYS = {"filter_version", "targets"}
_TARGET_FACT_KEYS = {"profile_sha256", "profile_name", "weights"}
_WEIGHTS_KEYS = {"wd", "detectors"}
_PARITY_KEYS = {"pixels", "model", "tags", "regions", "rules"}
_ERROR = "Invalid replay projection row"
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_REF = re.compile(r"[0-9a-f]{32}\Z")


class ReplayProjectionError(ValueError):
    """Generic refusal. Messages carry no refs, tags or frame content."""


def _require(ok):
    if not ok:
        raise ReplayProjectionError(_ERROR)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _pin(value):
    return type(value) is str and _PIN.fullmatch(value) is not None


def _valid_tag(tag):
    return (type(tag) is str and bool(tag) and tag.isprintable()
            and not any(c.isspace() for c in tag))


def _general_copy(result):
    """Validated copy of ``result.merged_tags.general`` (tag -> score)."""
    _require(isinstance(result, dict))
    merged = result.get("merged_tags")
    _require(isinstance(merged, dict) and "general" in merged)
    general = merged["general"]
    _require(type(general) is dict)
    copied = {}
    for tag, score in general.items():
        _require(_valid_tag(tag) and type(score) in (int, float)
                 and math.isfinite(score) and 0 <= score <= 1)
        copied[tag] = score
    return copied


def _parity_commitment(result, parity, index, ref):
    """Recompute the stock parity receipt and commit to it canonically."""
    _require(type(parity) is dict and set(parity) == _PARITY_KEYS
             and all(_pin(value) for value in parity.values()))
    try:
        computed = frame_signature(result)
    except ReplayProjectionError:
        raise
    except Exception:
        raise ReplayProjectionError(_ERROR) from None
    _require(computed == parity)
    return _digest(["pod-parity-v1", index, ref, parity])


class ReplayProjector:
    """One-pass pod-side projector over verified replay rows.

    ``plan_sha256`` is the source plan pin the rows belong to; it seeds
    the sequence chain and must equal the terminal ``end``. Feed rows in
    their actual replay order, then call ``finish()`` exactly once for
    the terminal receipt. Feeding after finish (or finishing twice)
    refuses.
    """

    def __init__(self, *, plan_sha256):
        _require(_pin(plan_sha256))
        self._plan_sha256 = plan_sha256
        self._seq = _digest([SCHEMA, plan_sha256])
        self._rows = 0
        self._by_target = {}
        self._finished = False

    def feed(self, row):
        """Project one verified replay row into its compact form."""
        _require(not self._finished and isinstance(row, dict)
                 and set(row) == _ROW_KEYS)
        index, ref, target = row["index"], row["ref"], row["target"]
        _require(type(index) is int and index >= 0
                 and type(ref) is str and _REF.fullmatch(ref) is not None
                 and type(target) is int and target >= 0
                 and type(row["profile"]) is str and bool(row["profile"])
                 and _pin(row["profile_digest"])
                 and type(row["caption"]) is str)
        general = _general_copy(row["result"])
        parity_commitment = _parity_commitment(row["result"], row["parity"],
                                               index, ref)
        record = [index, ref, target, row["profile"], row["profile_digest"],
                  [[tag, general[tag]] for tag in sorted(general)],
                  parity_commitment]
        self._seq = _digest([self._seq, record])
        self._rows += 1
        key = str(target)
        self._by_target[key] = self._by_target.get(key, 0) + 1
        return dict(index=index, ref=ref, target=target,
                    profile=row["profile"],
                    profile_digest=row["profile_digest"], general=general,
                    parity_commitment=parity_commitment, seq=self._seq)

    def finish(self):
        """Return the projection terminal receipt for the fed sequence."""
        _require(not self._finished)
        self._finished = True
        return dict(end=self._plan_sha256, sequence_sha256=self._seq,
                    rows=self._rows,
                    by_target=dict(sorted(self._by_target.items(),
                                          key=lambda kv: int(kv[0]))))


def _checked_replay_facts(raw):
    """Validate independently expected replay facts (strict mode pins).

    ``raw`` is supplied by the caller from outside the stream (never
    derived from the rows being checked): the exact filter version and,
    per target index, the validated profile pin/name and the expected
    WD/detector weight pins.
    """
    _require(isinstance(raw, Mapping) and set(raw) == _FACT_KEYS
             and _pin(raw["filter_version"]))
    targets = raw["targets"]
    _require(not isinstance(targets, (str, bytes, Mapping))
             and isinstance(targets, Iterable))
    targets = tuple(targets)
    _require(bool(targets))
    checked = []
    for item in targets:
        _require(isinstance(item, Mapping) and set(item) == _TARGET_FACT_KEYS
                 and _pin(item["profile_sha256"])
                 and type(item["profile_name"]) is str and bool(item["profile_name"]))
        weights = item["weights"]
        _require(isinstance(weights, Mapping) and set(weights) == _WEIGHTS_KEYS
                 and _pin(weights["wd"]) and isinstance(weights["detectors"], Mapping))
        detectors = {}
        for name, det_pin in weights["detectors"].items():
            _require(type(name) is str and bool(name) and _pin(det_pin))
            detectors[name] = det_pin
        checked.append({
            "profile_sha256": item["profile_sha256"],
            "profile_name": item["profile_name"],
            "weights": {"wd": weights["wd"], "detectors": detectors},
        })
    return {"filter_version": raw["filter_version"], "targets": tuple(checked)}


class ProjectedStream:
    """Typed one-pass iterator of compact rows with a deferred final.

    The terminal receipt exists only after the underlying rows are
    exhausted: ``terminal``/``expect_terminal()`` before that raise
    ``ReplayProjectionError``, and exactly the exhausting ``next()``
    finalizes the projector once. This is the shape the laptop adapter
    consumes as its deferred replay-terminal reader -- no list()
    materialisation and no second pass anywhere. Abandoning the stream
    early (or an underlying error) leaves no terminal at all. Any
    upstream, feed or finish error latches the stream failed forever:
    later ``next()`` calls raise immediately without polling upstream
    again, and no terminal ever appears.
    """

    def __init__(self, rows, *, plan_sha256, expected_replay_facts=None,
                 expected_refs=None):
        self._projector = ReplayProjector(plan_sha256=plan_sha256)
        self._plan_sha256 = plan_sha256
        self._facts = (None if expected_replay_facts is None
                       else _checked_replay_facts(expected_replay_facts))
        # Strict mode is all-or-nothing: facts without the full expected
        # ref sequence (or refs without facts) refuse at construction.
        _require((self._facts is None) == (expected_refs is None))
        if expected_refs is None:
            self._expected_refs = None
        else:
            _require(not isinstance(expected_refs, (str, bytes, Mapping))
                     and isinstance(expected_refs, Iterable))
            refs = tuple(expected_refs)
            _require(bool(refs) and len(set(refs)) == len(refs)
                     and all(type(ref) is str and _REF.fullmatch(ref)
                             for ref in refs))
            self._expected_refs = refs
        self._strict_pos = 0
        self._receipt_targets = {}
        self._rows = iter(rows)
        self._terminal = None
        self._failed = False

    def _feed_verified(self, row):
        """Strict mode: verify every replay receipt field, then project."""
        _require(isinstance(row, dict) and set(row) == _REPLAY_ROW_KEYS)
        _require(type(row["model_calls"]) is int and row["model_calls"] == 0)
        _require(type(row["filter_version"]) is str
                 and row["filter_version"] == self._facts["filter_version"])
        target = row["target"]
        _require(type(target) is int
                 and 0 <= target < len(self._facts["targets"]))
        # Full frame-major order by counter: index/ref/target are pinned
        # to this position; duplicates, extras and reordering refuse.
        total_targets = len(self._facts["targets"])
        expected_index, expected_target = divmod(self._strict_pos, total_targets)
        _require(self._strict_pos < len(self._expected_refs) * total_targets
                 and type(row["index"]) is int and row["index"] == expected_index
                 and target == expected_target
                 and row["ref"] == self._expected_refs[expected_index])
        expected = self._facts["targets"][target]
        _require(row["profile_digest"] == expected["profile_sha256"]
                 and row["profile"] == expected["profile_name"])
        weights = row["weights_sha256"]
        _require(isinstance(weights, dict) and set(weights) == _WEIGHTS_KEYS
                 and weights["wd"] == expected["weights"]["wd"]
                 and isinstance(weights["detectors"], dict)
                 and weights["detectors"] == expected["weights"]["detectors"])
        # Declared weights must equal the actual WD/detector identities
        # carried by the result itself, not just the expected pins.
        result = row["result"]
        _require(isinstance(result, dict))
        model = result.get("model")
        _require(isinstance(model, dict) and isinstance(model.get("identity"), dict)
                 and isinstance(model["identity"].get("files"), dict))
        actual_wd = model["identity"]["files"].get("weights")
        geometry = result.get("geometry")
        _require(isinstance(geometry, dict) and isinstance(geometry.get("yolo"), list))
        actual_detectors = {}
        for entry in geometry["yolo"]:
            _require(isinstance(entry, dict) and type(entry.get("name")) is str
                     and entry["name"] not in actual_detectors)
            identity = entry.get("model_identity")
            _require(isinstance(identity, dict)
                     and isinstance(identity.get("files"), dict)
                     and _pin(identity["files"].get("weights")))
            actual_detectors[entry["name"]] = identity["files"]["weights"]
        _require(actual_wd == weights["wd"]
                 and actual_detectors == weights["detectors"])
        self._receipt_targets[target] = {
            "profile_sha256": expected["profile_sha256"],
            "profile_name": expected["profile_name"],
            "weights_sha256": {"wd": weights["wd"],
                               "detectors": dict(weights["detectors"])},
        }
        compact = self._projector.feed({key: row[key] for key in _ROW_KEYS})
        self._strict_pos += 1
        return compact

    def __iter__(self):
        return self

    def __next__(self):
        if self._terminal is not None:
            raise StopIteration
        if self._failed:
            raise ReplayProjectionError(_ERROR)
        try:
            row = next(self._rows)
        except StopIteration:
            try:
                if self._facts is not None:
                    # Incomplete strict stream (EOF before the full
                    # expected sequence): no terminal, no receipt, and
                    # the failure latches like any other feed error.
                    _require(self._strict_pos
                             == len(self._expected_refs) * len(self._facts["targets"]))
                    _require(set(self._receipt_targets)
                             == set(range(len(self._facts["targets"]))))
                self._terminal = self._projector.finish()
            except Exception:
                self._failed = True
                raise ReplayProjectionError(_ERROR) from None
            raise
        except Exception:
            self._failed = True
            raise ReplayProjectionError(_ERROR) from None
        try:
            return (self._feed_verified(row) if self._facts is not None
                    else self._projector.feed(row))
        except ReplayProjectionError:
            self._failed = True
            raise
        except Exception:
            self._failed = True
            raise ReplayProjectionError(_ERROR) from None

    @property
    def terminal(self):
        if self._terminal is None:
            raise ReplayProjectionError(_ERROR)
        return dict(self._terminal, by_target=dict(self._terminal["by_target"]))

    def expect_terminal(self):
        return self.terminal

    @property
    def replay_receipt(self):
        """Verified replay facts, available only after EOF (strict mode).

        Binds the verified per-target weights/profile/filter facts to
        this stream's plan and projection sequence. Before exhaustion,
        in legacy mode, or when some expected target never appeared, it
        raises like ``terminal`` -- a partial stream gets no receipt.
        """
        _require(self._facts is not None and self._terminal is not None)
        _require(set(self._receipt_targets)
                 == set(range(len(self._facts["targets"]))))
        base = {
            "plan_sha256": self._plan_sha256,
            "sequence_sha256": self._terminal["sequence_sha256"],
            "rows": self._terminal["rows"],
            "filter_version": self._facts["filter_version"],
            "targets": tuple(
                {"profile_sha256": recorded["profile_sha256"],
                 "profile_name": recorded["profile_name"],
                 "weights_sha256": {
                     "wd": recorded["weights_sha256"]["wd"],
                     "detectors": dict(
                         recorded["weights_sha256"]["detectors"])}}
                for recorded in (self._receipt_targets[i]
                                 for i in range(len(self._facts["targets"])))),
            "by_target": dict(self._terminal["by_target"]),
            "model_calls": 0,
            "refs_sha256": _digest(list(self._expected_refs)),
        }
        return {**base, "receipt_sha256": _digest(base)}

    def expect_replay_receipt(self):
        return self.replay_receipt


def project_stream(rows, *, plan_sha256, terminal_sink=None):
    """Yield compact rows for ``rows``; append the terminal on exhaustion.

    The terminal receipt is appended to ``terminal_sink`` (a list) only
    after the input iterable is fully consumed without error; a caller
    that stops early gets no terminal and must discard the prefix. For
    a typed final, prefer ``ProjectedStream`` directly.
    """
    stream = ProjectedStream(rows, plan_sha256=plan_sha256)
    yield from stream
    if terminal_sink is not None:
        terminal_sink.append(stream.terminal)


__all__ = [
    "SCHEMA", "ProjectedStream", "ReplayProjectionError", "ReplayProjector",
    "project_stream",
]
