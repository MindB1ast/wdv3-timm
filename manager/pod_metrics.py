"""Streaming operator-side cohort metrics for pod results (task 3.4 core only).

This module is the laptop-side scoring core: general-tag predictions arrive
one frame at a time, in any frame/profile interleaving and any per-profile
frame order, and only O(1) aggregates per profile are retained (plus one
coverage bitmap of one bit per cohort frame per profile, and one 32-byte
SHA-256 record digest per fed frame per profile until the profile is
sealed). Per-frame prediction/reference sets are consumed transiently;
scalar sums (exact ``Fraction`` macro sums), declared cost/measurement
integers, and canonical SHA-256 stream commitments bound to profile,
manifest, frame identity and image/label pins are kept instead of rows.

Trust is anchored, not asserted: the constructor requires the trusted
Manager split manifest in the exact ``manager.optimizer_data._persist_split``
shape used by ``manager.pod_preparation`` (``schema_version=1``,
``source_digest``, ``vocabulary_sha256``, ``closed_snapshot``, ``groups``
of ``[group_key, part]``, optional ``parent``/``pod_preparation``), checks
``digest(manifest) == manifest_sha256`` with the same canonical JSON digest
as ``manager.optimizer_contract`` (the manifest digest recorded by
``pod_preparation.check_seal`` / ``plan.split_sha256``), and requires a
full, independent projection of ``optimizer_split_frames`` rows
(``ref, frame_id, group_key, part, image_sha256, label_sha256, frame_body``)
plus the pinned digest of the search snapshot those rows reconstruct
and the pinned ``[frame_id, group_key, part]`` assignments digest from
the Manager split (binding each frame to its group; ``pixel_sha256``
is mandatory in every body, with no ``frame_id`` fallback identity).
The projection must cover exactly the manifest ``search`` groups -- a
subset (a dropped group, or a frame dropped inside a group) is refused,
not silently scored -- and its ``group_key`` column (never the snapshot
frame's own ``group``) is the cohort group. ``ExpectedFrame.size`` is the
pixel-size category derived from the frame body's width/height
(<512**2 ``small``, <1024**2 ``medium``, else ``large``, exactly as
``audit.cohort_search_replay``); it is unrelated to a pod ``Original.size``
byte count, which the scoring adapter handles separately. Pixel-duplicate
search rows collapse to the smallest-``frame_id`` representative, exactly
like ``optimizer_data._unique_pixels``/``search_snapshot``. The vocabulary
is accepted only as real WD CSV ``bytes`` whose SHA-256 equals the pinned
``vocabulary_sha256``; there is no unverified-name-set path.

Expectations are frozen at construction: projection rows are materialised
and deep-copied once, profiles are copied, and caller mappings/iterables
are never consulted again. Mutating caller data between profiles cannot
change the cohort, its pins or its groups (references are still consulted
per frame, but always checked against the frozen label pins).

Both the whole run and every profile must explicitly declare the
``reuse_only`` header (``complete is True``, ``mode="reuse_only"``, all
model-call counters exact integer zeros). Initial inference can never be
mixed into a reuse-only score. Any error raised while a stream is being
fed -- including a ``TypeError`` or any other public-input error, not only
``PodMetricsError`` -- irreversibly poisons the scorer: later ``finalize``
always refuses, even if the caller then supplies the missing/correct rows.

The result is operator-only: ``status="research_only"``, ``eligible=False``
always. There is deliberately no agent projection in this module. Disclosure
to an agent remains a separate step that must pass the publication-history
check; nothing here performs or bypasses that check. This module does no
file (beyond reading caller-supplied row mappings), network, model or
archive I/O: the integrator feeds it rows extracted upstream (see
``docs/pod-metrics.md`` and the operator adapter in ``manager/pod_scoring.py``).
"""
import copy
import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import wraps
from hashlib import sha256
from io import StringIO
import json
import re

SCHEMA = "pod-cohort-metrics-v1"
MIN_GROUPS = 5
PROFILES = {"A", "C", "E", "G-fast", "G", "H"} | {f"P{i:02}" for i in range(1, 25)}
CALLS = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
SIZES = ("small", "medium", "large")
PARTS = ("search", "closed", "analysis")
LABEL_STATUSES = ("verified", "unverified", "prediction", "none")

_ERROR = "Invalid or incomplete pod metrics projection"
_MAX_MEASUREMENTS = 32
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_REF = re.compile(r"[0-9a-f]{32}\Z")


class PodMetricsError(ValueError):
    """Generic refusal. Messages carry no frame keys, groups or tag names."""

    def __init__(self, message=_ERROR):
        super().__init__(message)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    """Canonical SHA-256 hex digest, identical to the cohort scorer's."""
    return sha256(_canonical(value)).hexdigest()


def _require(ok):
    if not ok:
        raise PodMetricsError()


def _pin(value):
    return type(value) is str and _PIN.fullmatch(value) is not None


def _valid_tag(tag):
    return (type(tag) is str and bool(tag) and tag.isprintable()
            and not any(c.isspace() for c in tag))


def _tags(values):
    """Consume one tag collection (current frame only) into a set."""
    _require(not isinstance(values, (str, bytes, bytearray, Mapping)))
    try:
        iterator = iter(values)
    except Exception:
        raise PodMetricsError() from None
    tags = set()
    try:
        for tag in iterator:
            _require(_valid_tag(tag))
            tags.add(tag)
    except PodMetricsError:
        raise
    except Exception:
        raise PodMetricsError() from None
    return tags


def label_sha256(general_tags):
    """Reference pin: SHA-256 of UTF-8 ``" ".join(sorted(set(tags)))``."""
    tags = _tags(general_tags)
    return sha256(" ".join(sorted(tags)).encode("utf-8")).hexdigest()


def _divide(a, b):
    return Fraction(a, b) if b else Fraction(0)


def _rates(share, recall):
    return dict(match_share=share, recall=recall,
                f1=_divide(2 * share * recall, share + recall))


def _reuse_header(complete, mode, model_calls):
    return (complete is True and mode == "reuse_only"
            and isinstance(model_calls, Mapping) and CALLS <= set(model_calls)
            and all(type(n) is int and n == 0 for n in model_calls.values()))


def _vocabulary(raw, pin):
    """Category-0 names from real WD CSV bytes, validated as in the old scorer."""
    _require(type(raw) is bytes and sha256(raw).hexdigest() == pin)
    try:
        rows = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        _require(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames)
                 and {"name", "category"} <= set(rows.fieldnames))
        seen, general = set(), set()
        for row in rows:
            _require(None not in row and None not in row.values()
                     and row["category"] in {"0", "4", "9"})
            _require(_valid_tag(row["name"]) and row["name"] not in seen)
            seen.add(row["name"])
            if row["category"] == "0":
                general.add(row["name"])
    except (UnicodeDecodeError, csv.Error, AttributeError):
        raise PodMetricsError() from None
    _require(general)
    return frozenset(general)


def _trusted_manifest(manifest, manifest_sha256, vocabulary_sha256):
    """Split manifest exactly as ``optimizer_data._persist_split`` builds it.

    Returns (search group keys, closed group count, group -> part map).
    DB-side seal checks (``pod_preparation.check_seal``) stay with the caller
    that extracted this manifest from the trusted record; here the digest,
    shape, vocabulary pin and group assignment are rechecked.
    """
    _require(isinstance(manifest, Mapping))
    required = {"schema_version", "source_digest", "vocabulary_sha256",
                "closed_snapshot", "groups"}
    _require(required <= set(manifest) <= required | {"parent", "pod_preparation"}
             and type(manifest["schema_version"]) is int
             and manifest["schema_version"] == 1
             and _pin(manifest["source_digest"]) and _pin(manifest["closed_snapshot"])
             and manifest["vocabulary_sha256"] == vocabulary_sha256
             and all(_pin(manifest[k]) for k in ("parent", "pod_preparation")
                     if k in manifest))
    search, closed, part_by_group = set(), set(), {}
    groups = manifest["groups"]
    _require(isinstance(groups, (list, tuple)))
    for entry in groups:
        _require(isinstance(entry, (list, tuple)) and len(entry) == 2)
        key, part = entry
        _require(type(key) is str and bool(key) and part in PARTS
                 and key not in part_by_group)
        part_by_group[key] = part
        if part == "search":
            search.add(key)
        elif part == "closed":
            closed.add(key)
    _require(search)
    try:
        _require(digest(manifest) == manifest_sha256)
    except PodMetricsError:
        raise
    except Exception:
        raise PodMetricsError() from None
    return frozenset(search), len(closed), part_by_group


@dataclass(frozen=True)
class ExpectedFrame:
    """One pinned cohort frame (metadata only; references stay caller-owned).

    ``key`` is the split ``frame_id``; ``group`` is the split ``group_key``
    (never the snapshot frame's own ``group``); ``size`` is the pixel-size
    category (see module docstring), not a byte count.
    """

    key: str
    image_sha256: str
    label_sha256: str
    group: str
    size: str

    def __post_init__(self):
        _require(type(self.key) is str and bool(self.key)
                 and type(self.group) is str and bool(self.group)
                 and _pin(self.image_sha256) and _pin(self.label_sha256)
                 and self.size in SIZES)


@dataclass(frozen=True)
class SplitFrame:
    """One ``optimizer_split_frames`` projection row.

    ``ref`` is the split row's fresh ref (the value a pod search plan
    carries as the new ``Original.ref``); ``frame_body`` is the stored
    canonical frame mapping (or its JSON text/bytes) whose nested fields
    are cross-checked against the columns at projection time. The body's
    ``group`` value is snapshot metadata for the search-snapshot digest
    only; the cohort group always comes from ``group_key``.
    """

    ref: str
    frame_id: str
    group_key: str
    part: str
    image_sha256: str
    label_sha256: object
    frame_body: object

    def __post_init__(self):
        _require(type(self.ref) is str and _REF.fullmatch(self.ref) is not None
                 and type(self.frame_id) is str and bool(self.frame_id)
                 and type(self.group_key) is str and bool(self.group_key)
                 and self.part in PARTS and _pin(self.image_sha256)
                 and (self.label_sha256 is None or _pin(self.label_sha256))
                 and isinstance(self.frame_body, (Mapping, str, bytes, bytearray)))


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _parse_body(body):
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8")
    if isinstance(body, str):
        body = json.loads(body, object_pairs_hook=_unique_pairs)
    _require(isinstance(body, Mapping))
    return copy.deepcopy(dict(body))


def _coerce_split_row(raw):
    fields = ("ref", "frame_id", "group_key", "part", "image_sha256",
              "label_sha256", "frame_body")
    if isinstance(raw, SplitFrame):
        values = {name: getattr(raw, name) for name in fields}
    else:
        _require(isinstance(raw, Mapping) and set(raw) == set(fields))
        values = {name: raw[name] for name in fields}
    ref, frame_id, group_key, part = (values["ref"], values["frame_id"],
                                      values["group_key"], values["part"])
    image, label = values["image_sha256"], values["label_sha256"]
    _require(type(ref) is str and _REF.fullmatch(ref) is not None
             and type(frame_id) is str and bool(frame_id)
             and type(group_key) is str and bool(group_key)
             and part in PARTS and _pin(image)
             and (label is None or _pin(label)))
    return ref, frame_id, group_key, part, image, label, _parse_body(values["frame_body"])


def _validate_body(body, frame_id, image, label):
    allowed = {"id", "image_sha256", "label_status", "label_sha256", "evidence",
               "width", "height", "group", "pixel_sha256"}
    _require({"id", "image_sha256", "label_status"} <= set(body) <= allowed
             and body["id"] == frame_id and body["image_sha256"] == image
             and body["label_status"] in LABEL_STATUSES)
    body_label = body.get("label_sha256")
    if body["label_status"] == "none":
        _require(body_label is None and label is None)
    else:
        _require(_pin(body_label) and body_label == label)
    evidence = body.get("evidence", {})
    _require(isinstance(evidence, Mapping)
             and all(type(k) is str and bool(k) and _pin(v)
                     for k, v in evidence.items()))
    width, height = body.get("width"), body.get("height")
    if width is not None or height is not None:
        _require(type(width) is int and type(height) is int and width > 0 and height > 0)
    else:
        width = height = None
    pixel = body.get("pixel_sha256")
    # Mandatory, exactly as optimizer_data._unique_pixels keys frames by
    # frame["pixel_sha256"]: there is no frame_id fallback identity.
    _require(_pin(pixel))
    group = body.get("group")
    if group is not None:
        _require(type(group) is str)
    return body["label_status"], width, height, pixel


def _size_category(width, height):
    pixels = width * height
    return "small" if pixels < 512 ** 2 else "medium" if pixels < 1024 ** 2 else "large"


def _project_split(rows, part_by_group, search_groups, vocabulary_sha256,
                   search_snapshot_sha256, group_assignments_sha256):
    """Validate a full split projection; return frozen cohort metadata.

    Returns ``(frames_by_id, by_ref, ref_by_id)`` where ``frames_by_id`` is
    a freshly built dict (insertion order = sorted ``frame_id``) of frozen
    ``ExpectedFrame`` values, and ``by_ref`` maps each representative
    search row's (new) ``ref`` to its ``frame_id`` -- the bijection a pod
    search plan's ``Original.ref`` values must match. Nothing caller-owned
    is retained: bodies are deep-copied for the snapshot check and dropped.
    """
    _require(_pin(search_snapshot_sha256) and _pin(group_assignments_sha256)
             and not isinstance(rows, (str, bytes, bytearray, Mapping))
             and isinstance(rows, Iterable))
    all_rows, seen_refs, seen_ids = [], set(), set()
    for raw in rows:
        ref, frame_id, group_key, part, image, label, body = _coerce_split_row(raw)
        _require(part_by_group.get(group_key) == part
                 and ref not in seen_refs and frame_id not in seen_ids)
        seen_refs.add(ref)
        seen_ids.add(frame_id)
        status, width, height, pixel = _validate_body(body, frame_id, image, label)
        all_rows.append(dict(ref=ref, frame_id=frame_id, group_key=group_key,
                             part=part, image_sha256=image, label_sha256=label,
                             body=body, label_status=status, width=width,
                             height=height, pixel_sha256=pixel))
    _require(all_rows)
    # Authoritative frame -> group binding: the manifest pin binds the set
    # of groups and the snapshot pin binds frame bodies, but neither binds
    # which group_key belongs to which frame_id. The caller-supplied pin
    # over the full projection's [frame_id, group_key, part] rows (sorted
    # by frame_id, as selected from the Manager split) closes that gap:
    # permuting group_keys among frames keeps both other pins yet refuses.
    assignments = [[r["frame_id"], r["group_key"], r["part"]]
                   for r in sorted(all_rows, key=lambda r: r["frame_id"])]
    _require(digest(assignments) == group_assignments_sha256)
    search_rows = [r for r in all_rows if r["part"] == "search"]
    _require(search_rows)
    # One representative per pixel identity (smallest frame_id), mirroring
    # optimizer_data._unique_pixels; contradictory labels on one pixel refuse.
    representative = {}
    for row in sorted(search_rows, key=lambda r: r["frame_id"]):
        key = row["pixel_sha256"]  # mandatory (validated above); no fallback
        prior = representative.get(key)
        if prior is None:
            representative[key] = row
        else:
            _require((prior["label_status"], prior["label_sha256"])
                     == (row["label_status"], row["label_sha256"]))
    reps = sorted(representative.values(), key=lambda r: r["frame_id"])
    _require(reps and {r["group_key"] for r in reps} == set(search_groups)
             and len({r["image_sha256"] for r in reps}) == len(reps))
    frames, by_ref, ref_by_id = {}, {}, {}
    for row in reps:
        _require(_pin(row["label_sha256"])
                 and type(row["width"]) is int and type(row["height"]) is int)
        expected = ExpectedFrame(
            key=row["frame_id"], image_sha256=row["image_sha256"],
            label_sha256=row["label_sha256"], group=row["group_key"],
            size=_size_category(row["width"], row["height"]))
        frames[expected.key] = expected
        by_ref[row["ref"]] = expected.key
        ref_by_id[expected.key] = row["ref"]
    # Completeness anchor: the representatives' bodies must reconstruct the
    # pinned search snapshot exactly. Dropping (or adding) any search frame
    # inside a group changes this digest even when every group stays present.
    subset = {"schema_version": 1, "vocabulary_sha256": vocabulary_sha256,
              "frames": [r["body"] for r in reps]}
    try:
        try:
            from .optimizer_contract import snapshot_digest
        except ImportError:  # loaded outside the manager package
            from manager.optimizer_contract import snapshot_digest
        _require(snapshot_digest(subset) == search_snapshot_sha256)
    except PodMetricsError:
        raise
    except Exception:
        raise PodMetricsError() from None
    return frames, by_ref, ref_by_id


def group_assignments_sha256(rows):
    """Canonical pin of frame -> group assignments over projection rows.

    ``rows`` items are ``SplitFrame`` values or mappings carrying at least
    ``frame_id``/``group_key``/``part`` (e.g. a Manager
    ``SELECT frame_id, group_key, part FROM optimizer_split_frames``
    projection). The pin is ``digest`` of ``[frame_id, group_key, part]``
    lists sorted by ``frame_id`` -- passing it back to the scorer binds
    every frame to its authoritative split group.
    """
    try:
        assignments = []
        for raw in rows:
            if isinstance(raw, SplitFrame):
                frame_id, group_key, part = raw.frame_id, raw.group_key, raw.part
            else:
                _require(isinstance(raw, Mapping)
                         and {"frame_id", "group_key", "part"} <= set(raw))
                frame_id, group_key, part = (raw["frame_id"], raw["group_key"],
                                             raw["part"])
            _require(type(frame_id) is str and bool(frame_id)
                     and type(group_key) is str and bool(group_key)
                     and part in PARTS)
            assignments.append([frame_id, group_key, part])
        _require(assignments
                 and len({a[0] for a in assignments}) == len(assignments))
        assignments.sort(key=lambda a: a[0])
        return digest(assignments)
    except PodMetricsError:
        raise
    except Exception:
        raise PodMetricsError() from None


def project_split_frames(rows, *, manifest, manifest_sha256, vocabulary_sha256,
                         search_snapshot_sha256, group_assignments_sha256):
    """Validate a full ``optimizer_split_frames`` projection standalone.

    Returns the representative search ``ExpectedFrame`` values in sorted
    ``frame_id`` order. Raises only ``PodMetricsError`` on bad input.
    """
    try:
        _require(_pin(manifest_sha256) and _pin(vocabulary_sha256))
        search_groups, _closed, part_by_group = _trusted_manifest(
            manifest, manifest_sha256, vocabulary_sha256)
        frames, _by_ref, _ref_by_id = _project_split(
            rows, part_by_group, search_groups, vocabulary_sha256,
            search_snapshot_sha256, group_assignments_sha256)
        return tuple(frames[key] for key in sorted(frames))
    except PodMetricsError:
        raise
    except Exception:
        raise PodMetricsError() from None


def _poison(method):
    """Any error while feeding a stream irreversibly fails it.

    ``PodMetricsError`` and every other exception raised by public input
    handling (``TypeError`` from bad argument types, generators raising
    mid-iteration, unhashable keys, ...) poison the scorer and surface as
    the generic ``PodMetricsError`` with no input content.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except PodMetricsError:
            self._failed = True
            raise
        except Exception:
            self._failed = True
            raise PodMetricsError() from None

    return wrapper


@dataclass
class _ProfileState:
    profile_sha256: str
    cost_us: int
    measurements: dict
    ended: bool = False
    failed: bool = False
    matches_all: int = 0
    emitted: int = 0
    reference_all: int = 0
    matches_reachable: int = 0
    reference_reachable: int = 0
    oov: int = 0
    macro_p_all: Fraction = Fraction(0)
    macro_q_all: Fraction = Fraction(0)
    macro_p_reachable: Fraction = Fraction(0)
    macro_q_reachable: Fraction = Fraction(0)
    coverage_count: int = 0
    coverage_bitmap: bytearray = field(default_factory=bytearray)
    output_count: int = 0
    output_digests: list = field(default_factory=list)
    output_sha256: object = None
    delta_count: int = 0
    delta_digests: list = field(default_factory=list)
    delta_sha256: object = None


class StreamingScorer:
    """Incremental cohort scorer. Operator-side only; never an agent view.

    ``manifest``/``manifest_sha256`` are the trusted split manifest and its
    digest (see module docstring). ``split_frames`` is a one-shot iterable
    of ``optimizer_split_frames`` projection rows (``SplitFrame`` values or
    exact-key mappings with a ``frame_body`` mapping/JSON); it is consumed
    and frozen exactly once at construction. ``search_snapshot_sha256``
    pins the search snapshot reconstructed from the representative rows'
    bodies, so the projection must be complete -- every manifest search
    group, and every frame inside each group. ``group_assignments_sha256``
    pins the canonical digest of ``[frame_id, group_key, part]`` rows
    sorted by ``frame_id`` over the full projection, as selected from
    the Manager split, so permuting group_keys among frames (same group
    set, same snapshot) refuses. Frames receive stable
    indexes in sorted ``frame_id`` order; coverage per profile is an exact
    bitmap over those indexes, and a duplicate index is refused immediately.

    ``references`` is caller-owned and is consulted on every ``add_frame``
    (per profile-frame, never cached across profiles): a mapping
    ``key -> tags`` or ``key -> {"general": tags, ...}``, or a callable
    ``key ->`` either form (returning ``None`` is invalid). Only expected
    keys are consulted, so a provider backed by a larger store is fine,
    but if the provider changes what it returns for a frame, the new
    answer is checked against the pinned label hash and any mismatch
    poisons the whole scorer.

    ``general_vocabulary`` must be real WD CSV ``bytes`` pin-checked
    against ``vocabulary_sha256``. The parsed category-0 name set is the
    vocabulary, not stream output, and is retained.

    Per profile the caller explicitly declares a reuse-only header
    (``begin_profile``), feeds general-tag predictions frame by frame
    (``add_frame``), then seals the profile (``end_profile``) which
    verifies exact bitmap coverage before any result exists.
    ``finalize`` requires every declared profile sealed and refuses
    forever after any feeding error.
    """

    def __init__(self, *, manifest, manifest_sha256, vocabulary_sha256, profiles,
                 split_frames, search_snapshot_sha256, group_assignments_sha256,
                 references, general_vocabulary, run_complete, run_mode,
                 run_model_calls, control_groups=None):
        try:
            self._construct(
                manifest=manifest, manifest_sha256=manifest_sha256,
                vocabulary_sha256=vocabulary_sha256, profiles=profiles,
                split_frames=split_frames,
                search_snapshot_sha256=search_snapshot_sha256,
                group_assignments_sha256=group_assignments_sha256,
                references=references, general_vocabulary=general_vocabulary,
                run_complete=run_complete, run_mode=run_mode,
                run_model_calls=run_model_calls, control_groups=control_groups)
        except PodMetricsError:
            raise
        except Exception:
            raise PodMetricsError() from None

    def _construct(self, *, manifest, manifest_sha256, vocabulary_sha256, profiles,
                   split_frames, search_snapshot_sha256, group_assignments_sha256,
                   references, general_vocabulary, run_complete, run_mode,
                   run_model_calls, control_groups):
        self._failed = False
        _require(_pin(manifest_sha256) and _pin(vocabulary_sha256)
                 and _pin(search_snapshot_sha256)
                 and _pin(group_assignments_sha256))
        search_groups, closed_count, part_by_group = _trusted_manifest(
            manifest, manifest_sha256, vocabulary_sha256)
        if control_groups is None:
            control_groups = closed_count
        _require(type(control_groups) is int and control_groups == closed_count)
        _require(_reuse_header(run_complete, run_mode, run_model_calls))
        _require(isinstance(profiles, Mapping) and "A" in profiles
                 and set(profiles) <= PROFILES
                 and all(_pin(pin) for pin in profiles.values())
                 and len(set(profiles.values())) == len(profiles))
        _require(type(general_vocabulary) is bytes)
        general = _vocabulary(general_vocabulary, vocabulary_sha256)
        _require(isinstance(references, Mapping) or callable(references))

        frames, by_ref, ref_by_id = _project_split(
            split_frames, part_by_group, search_groups, vocabulary_sha256,
            search_snapshot_sha256, group_assignments_sha256)

        index = {key: pos for pos, key in enumerate(sorted(frames))}
        full = bytearray(b"\xff" * ((len(index) + 7) // 8))
        if len(index) % 8:
            full[-1] = (1 << (len(index) % 8)) - 1

        self._manifest_sha256 = manifest_sha256
        self._search_snapshot_sha256 = search_snapshot_sha256
        self._group_assignments_sha256 = group_assignments_sha256
        self._vocabulary_sha256 = vocabulary_sha256
        self._control_groups = control_groups
        self._search_group_count = len(search_groups)
        self._profiles = dict(profiles)
        self._general = general
        self._references = references
        self._frames = frames
        self._by_ref = by_ref
        self._ref_by_id = ref_by_id
        self._frame_index = index
        self._frame_count = len(index)
        self._group_count = len(search_groups)
        self._full_bitmap = bytes(full)
        self._states = {}

    # -- frozen cohort queries (public input: bad queries poison too) --

    @_poison
    def expected_frames(self):
        """Frozen representative frames in sorted ``frame_id`` order."""
        return tuple(self._frames[key] for key in sorted(self._frames))

    @_poison
    def frame_id_for_ref(self, ref):
        """Map a pod plan ``Original.ref`` (split ref) to its ``frame_id``."""
        _require(type(ref) is str)
        try:
            return self._by_ref[ref]
        except (KeyError, TypeError):
            raise PodMetricsError() from None

    @_poison
    def expected_for_ref(self, ref):
        """Frozen ``ExpectedFrame`` for a pod plan ``Original.ref``."""
        return self._frames[self.frame_id_for_ref(ref)]

    @_poison
    def ref_for_frame(self, frame_key):
        """Map a ``frame_id`` back to its split-row (pod plan) ref."""
        _require(type(frame_key) is str)
        try:
            return self._ref_by_id[frame_key]
        except (KeyError, TypeError):
            raise PodMetricsError() from None

    # -- references (caller-owned, consulted per frame; pins are frozen) --

    def _expected(self, key):
        _require(type(key) is str and bool(key))
        try:
            return self._frames[key]
        except (KeyError, TypeError):
            raise PodMetricsError() from None

    def _reference(self, expected):
        # Consulted on every add: no caching across profiles or provider
        # changes, so a changed provider answer is rechecked (and, on pin
        # mismatch, poisons the scorer via the caller).
        try:
            if isinstance(self._references, Mapping):
                raw = self._references[expected.key]
            else:
                raw = self._references(expected.key)
        except PodMetricsError:
            raise
        except Exception:
            raise PodMetricsError() from None
        if isinstance(raw, Mapping):
            _require("general" in raw)
            raw = raw["general"]
        tags = _tags(raw)
        _require(sha256(" ".join(sorted(tags)).encode("utf-8")).hexdigest()
                 == expected.label_sha256)
        frozen = frozenset(tags)
        return frozen, len(frozen - self._general)

    # -- profile lifecycle --

    @_poison
    def begin_profile(self, name, *, profile_sha256, cost_us, complete, mode,
                      model_calls, measurements=None):
        """Declare one profile stream. ``cost_us`` is an exact int >= 0.

        ``complete``/``mode``/``model_calls`` are mandatory keyword
        arguments and must declare the reuse-only header explicitly.
        ``measurements`` is an optional bounded mapping of non-negative int
        measurements (e.g. duration/traffic/memory figures from upstream);
        values are copied and bound into the result, not interpreted.
        ``cost_us`` must not be repeated inside ``measurements``.
        """
        _require(not self._failed and type(name) is str and name in self._profiles
                 and name not in self._states
                 and profile_sha256 == self._profiles[name]
                 and type(cost_us) is int and cost_us >= 0
                 and _reuse_header(complete, mode, model_calls))
        if measurements is None:
            measurements = {}
        _require(isinstance(measurements, Mapping)
                 and len(measurements) <= _MAX_MEASUREMENTS
                 and "cost_us" not in measurements
                 and all(_valid_tag(key) and type(value) is int and value >= 0
                         for key, value in measurements.items()))
        state = _ProfileState(profile_sha256=profile_sha256, cost_us=cost_us,
                              measurements=dict(measurements))
        state.coverage_bitmap = bytearray(len(self._full_bitmap))
        self._states[name] = state

    @_poison
    def add_frame(self, profile, frame_key, *, image_sha256, general_tags):
        """Consume one frame's general predictions; retains no row."""
        state = self._states.get(profile) if type(profile) is str else None
        _require(not self._failed and state is not None
                 and not state.ended and not state.failed)
        expected = self._expected(frame_key)
        _require(image_sha256 == expected.image_sha256)
        predicted = _tags(general_tags)
        _require(predicted <= self._general)
        reference, oov = self._reference(expected)
        index = self._frame_index[expected.key]
        byte, mask = index >> 3, 1 << (index & 7)
        _require(not state.coverage_bitmap[byte] & mask)  # duplicate: refuse now

        matches = len(predicted & reference)
        emitted, total_ref = len(predicted), len(reference)
        reachable_ref = total_ref - oov
        state.matches_all += matches
        state.emitted += emitted
        state.reference_all += total_ref
        state.matches_reachable += matches
        state.reference_reachable += reachable_ref
        state.oov += oov
        state.macro_p_all += _divide(matches, emitted)
        state.macro_q_all += _divide(matches, total_ref)
        state.macro_p_reachable += _divide(matches, emitted)
        state.macro_q_reachable += _divide(matches, reachable_ref)
        state.coverage_count += 1
        state.coverage_bitmap[byte] |= mask
        state.output_count += 1
        state.output_digests.append(sha256(_canonical(
            ["pod-output-v1", expected.key, expected.image_sha256,
             expected.label_sha256, sorted(predicted)])).digest())
        state.delta_count += 1
        state.delta_digests.append(sha256(_canonical(
            ["pod-tag-delta-v1", expected.key, expected.image_sha256,
             expected.label_sha256, sorted(predicted - reference),
             sorted(reference - predicted)])).digest())

    def _coverage_ok(self, state):
        return (state.coverage_count == self._frame_count
                and bytes(state.coverage_bitmap) == self._full_bitmap)

    def _commitment(self, domain, name, state, digests):
        # Canonical order: record digests are sorted before combining, and
        # the seed binds profile code, profile pin, manifest and vocabulary.
        # Arrival order therefore cannot change a complete profile's
        # commitment, while swapping two frames' outputs still does.
        seed = _canonical([domain, name, state.profile_sha256,
                           self._manifest_sha256, self._vocabulary_sha256,
                           self._search_snapshot_sha256,
                           self._group_assignments_sha256])
        return sha256(seed + b"".join(sorted(digests))).hexdigest()

    @_poison
    def end_profile(self, name):
        """Seal a profile; exact bitmap coverage is verified here."""
        state = self._states.get(name) if type(name) is str else None
        _require(not self._failed and state is not None
                 and not state.ended and not state.failed)
        if not self._coverage_ok(state):
            state.failed = True
            raise PodMetricsError()
        state.output_sha256 = self._commitment(
            "pod-output-v1", name, state, state.output_digests)
        state.delta_sha256 = self._commitment(
            "pod-tag-delta-v1", name, state, state.delta_digests)
        state.output_digests.clear()
        state.delta_digests.clear()
        state.ended = True

    # -- final operator report --

    def _scope(self, state, reachable):
        if reachable:
            matches = state.matches_reachable
            reference = state.reference_reachable
            share = state.macro_p_reachable / self._frame_count
            recall = state.macro_q_reachable / self._frame_count
        else:
            matches = state.matches_all
            reference = state.reference_all
            share = state.macro_p_all / self._frame_count
            recall = state.macro_q_all / self._frame_count
        return dict(matches=matches, emitted=state.emitted, reference=reference,
                    missing=reference - matches,
                    unconfirmed=state.emitted - matches,
                    micro=_rates(_divide(matches, state.emitted),
                                 _divide(matches, reference)),
                    macro=_rates(share, recall))

    @staticmethod
    def _public(scope):
        out = dict(scope)
        out["micro"] = {k: float(v) for k, v in scope["micro"].items()}
        out["macro"] = {k: float(v) for k, v in scope["macro"].items()}
        return out

    @staticmethod
    def _delta(current, base):
        out = {}
        for key in ("matches", "emitted", "reference", "missing", "unconfirmed"):
            out[key] = current[key] - base[key]
        for mode in ("micro", "macro"):
            out[mode] = {k: float(current[mode][k] - base[mode][k])
                         for k in current[mode]}
        return out

    def finalize(self):
        """Return the operator-only report. Refuses after any stream error.

        An incomplete (unsealed) stream refuses without poisoning, so the
        caller may finish feeding; any other failure poisons permanently.
        """
        try:
            return self._finalize()
        except PodMetricsError:
            raise
        except Exception:
            self._failed = True
            raise PodMetricsError() from None

    def _finalize(self):
        _require(not self._failed and set(self._states) == set(self._profiles)
                 and all(s.ended and not s.failed and self._coverage_ok(s)
                         and s.output_sha256 is not None and s.delta_sha256 is not None
                         for s in self._states.values()))
        exact, costs = {}, {}
        for name, state in self._states.items():
            exact[name] = dict(all=self._scope(state, False),
                               reachable=self._scope(state, True))
            costs[name] = state.cost_us

        def macro(name):
            return exact[name]["all"]["macro"]

        eligible = [name for name in sorted(self._profiles)
                    if macro(name)["recall"] >= macro("A")["recall"]]
        selected = max(eligible,
                       key=lambda name: (macro(name)["f1"], -costs[name], name == "A"))

        profiles_out = {}
        for name in sorted(self._profiles):
            state = self._states[name]
            all_scope, reach_scope = exact[name]["all"], exact[name]["reachable"]
            base_all, base_reach = exact["A"]["all"], exact["A"]["reachable"]
            profiles_out[name] = dict(
                profile_sha256=state.profile_sha256,
                cost_us=state.cost_us,
                measurements=dict(state.measurements),
                frames=self._frame_count,
                oov=state.oov,
                coverage=dict(
                    count=state.coverage_count, complete=True,
                    bitmap_sha256=sha256(bytes(state.coverage_bitmap)).hexdigest()),
                output_commitment=dict(count=state.output_count,
                                       sha256=state.output_sha256),
                tag_delta_commitment=dict(count=state.delta_count,
                                          sha256=state.delta_sha256),
                all=self._public(all_scope),
                reachable=self._public(reach_scope),
                delta_vs_a=dict(
                    cost_us=state.cost_us - costs["A"],
                    oov=state.oov - self._states["A"].oov,
                    measurements={k: state.measurements[k]
                                  - self._states["A"].measurements[k]
                                  for k in sorted(state.measurements.keys()
                                                  & self._states["A"].measurements.keys())},
                    all=self._delta(all_scope, base_all),
                    reachable=self._delta(reach_scope, base_reach)))

        result = dict(
            schema=SCHEMA,
            status="research_only",
            eligible=False,
            preliminary=(self._frame_count < 100 or self._group_count < MIN_GROUPS
                         or self._control_groups < 20),
            frames=self._frame_count,
            groups=self._group_count,
            selected=selected,
            bindings=dict(
                manifest_sha256=self._manifest_sha256,
                search_snapshot_sha256=self._search_snapshot_sha256,
                group_assignments_sha256=self._group_assignments_sha256,
                vocabulary_sha256=self._vocabulary_sha256,
                profiles={name: self._profiles[name] for name in sorted(self._profiles)},
                control_groups=self._control_groups,
                search_groups=self._search_group_count),
            cost_us={name: costs[name] for name in sorted(costs)},
            profiles=profiles_out)
        result["result_sha256"] = digest(result)
        return result


__all__ = [
    "CALLS", "MIN_GROUPS", "PARTS", "PROFILES", "SCHEMA", "SIZES", "ExpectedFrame",
    "PodMetricsError", "SplitFrame", "StreamingScorer", "digest",
    "group_assignments_sha256", "label_sha256", "project_split_frames",
]
