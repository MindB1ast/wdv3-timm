"""Independent reuse_only consumer for ``pod-inference-jsonl`` archives.

The archive is the portable stage/score cache produced on the pod.  This
module re-derives every pin it relies on (plan, manifest schedule, profiles,
vocabulary, stage computation keys and artifact ids, region views and the
crop-parent linkage) from caller-supplied operator records, then reproduces
each result with the stock filter/assembly functions
(``comfy_evidence.apply_filters`` / ``formatted_text``) on the archived raw
evidence.  No originals, rasters, model loaders or calculator are imported
or called: filter-only variants are replayed from the archived scores, and
anything whose stages are absent from the archive is refused with an
explicit missing-crops plan instead of a hidden inference fallback.

Acceptance is one-pass and all-or-nothing.  ``verify``/``replay`` run a
single verification pass over the source (header, every row independently,
tail, producer counters against the archived stages, clean EOF and the
external archive receipt) and never emit even one result before that pass
completed: ``replay`` spools the verified rows into a private temporary
disk file and only then yields results from the spool, so a consumer can
never see a partial series of an archive that later fails its tail, EOF or
byte-pin check.  The unverified source is never reopened; after the
acceptance pass only the private spool is read.

The source is either a v1 JSONL path/stream or the trusted
``wdv3_server.archive_stream.PodRecords`` v2 adapter.  Byte pins are never
guessed and the two kinds are never confused: both must be bound to the
producer's published external receipt
(``{schema, archive, sha256, size}``), which is mandatory.
"""
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from .archive_stream import V1, V2, PodRecords, exact
from .contract import Plan, digest, is_hex
from .manifest import FORMATS, MIB, Original, check_manifest

SCHEMA = V1
MAX_LINE = 64 * MIB
ROW_KEYS = {"index", "profile", "identity", "raw", "result", "stages",
            "parity", "rgb_sha256", "caption"}
STAGE_BASE_KEYS = {"stage", "computation_key", "status", "artifact_id",
                   "inputs", "publication"}
CATEGORIES = ("general", "character", "ratings")
IDENTITY_KEYS = {"ref", "image_sha256", "size", "width", "height",
                 "pixel_sha256", "format", "status"}
# Rasters and local paths must never enter the portable cache.
_PATH_KEYS = {"image_png", "image_path", "relative_path"}
_MASK_KEYS = {"mask_png", "mask_blob", "mask_asset"}
COUNTER_KEYS = ("wd_load", "wd_inference", "yolo_load", "yolo_inference",
                "sam_inference")
RECEIPT_KEYS = {"schema", "archive", "sha256", "size"}
MISSING_SCHEMA = "pod-replay-missing-v1"


class ReplayError(ValueError):
    """Archive, pins or a replay request do not satisfy the reuse contract."""


class MissingCrops(ReplayError):
    """Required stages are absent; ``plan`` lists them without any inference."""

    def __init__(self, plan):
        entries = plan.get("entries", []) if isinstance(plan, dict) else []
        super().__init__(
            f"reuse_only miss: {len(entries)} missing stage(s); see plan")
        self.plan = plan


def _require(condition, message):
    if not condition:
        raise ReplayError(message)


# --------------------------------------------------------------------------
# Lazy stock imports: importing this module must stay free of torch, PIL,
# Manager and model code.  Everything heavy is loaded on first use, exactly
# like the pod inference bridge does.
# --------------------------------------------------------------------------

_OPS = None


def _ops():
    global _OPS
    if _OPS is None:
        from importlib import import_module

        from Scripts.workflow_api import runtime_module

        runtime = runtime_module()
        _OPS = import_module(runtime.__package__ + ".comfy_evidence")
    return _OPS


def _validate_profile(profile):
    from manager.optimizer_contract import validate_profile

    try:
        return validate_profile(profile)
    except Exception as exc:
        raise ReplayError(f"invalid profile: {exc}") from exc


def _policy_options(profile):
    from manager.optimizer_planner import policy_options

    return policy_options(profile)


def _content_hash(value):
    from manager.optimizer_contract import digest as content_digest

    return content_digest(value)


def _computation_key(stage, inputs):
    from Scripts.artifact_store import computation_key

    return computation_key(stage, inputs)


def _canonical(value):
    from Scripts.artifact_store import canonical_bytes

    return canonical_bytes(value)


def _frame_signature(frame):
    from Scripts.optimizer_parity import frame_signature

    return frame_signature(frame)


def _region_window(box, size, settings):
    from Scripts.region_window import pixel_box, region_window

    return pixel_box, region_window(box, size, SimpleNamespace(**settings))


def _detector_config():
    from Scripts.configs import DetectorConfig

    return DetectorConfig


def _evidence_hash(value):
    # comfy_evidence.digest formula (default JSON separators), used by the
    # producer for image_id and labels_sha256.
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _stock_caption(merged):
    # The stock caption formula is shared with the Manager admission via
    # the clean archive-semantics module (Manager delegates to it), so
    # the two gates cannot drift.
    from .archive_semantics import caption

    try:
        return caption(merged)
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError("archived caption is not reproducible") from exc


def _filter_version():
    """Digest of the stock filter/assembly module used for reproduction."""
    from Scripts.inference_plan import file_digest

    return file_digest(Path(_ops().__file__))


# --------------------------------------------------------------------------
# Operator-side vocabulary (independent pin for the score dictionary).
# --------------------------------------------------------------------------

def dictionary(path, expected):
    """Read ``selected_tags.csv`` bounded; require its SHA-256 pin."""
    _require(is_hex(expected, 64), "vocabulary pin is not a SHA-256")
    with Path(path).open("rb") as stream:
        raw = stream.read(8 * MIB + 1)
    _require(len(raw) <= 8 * MIB and hashlib.sha256(raw).hexdigest() == expected,
             "vocabulary file does not match its pin")
    mapping = {"0": "general", "4": "character", "9": "ratings"}
    labels = {name: set() for name in CATEGORIES}
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
        name = row["name"]
        _require(name and name not in seen and row["category"] in mapping,
                 "invalid vocabulary row")
        seen.add(name)
        labels[mapping[row["category"]]].add(name)
    _require(seen, "empty vocabulary")
    return labels


def _check_labels(labels):
    _require(type(labels) is dict and set(labels) == set(CATEGORIES),
             "labels must cover general/character/ratings")
    clean = {}
    seen = set()
    for category in CATEGORIES:
        names = labels[category]
        _require(type(names) in (set, frozenset)
                 and all(type(n) is str and n for n in names),
                 "labels must be a set of tag names")
        _require(not seen & set(names), "tag in two vocabulary categories")
        seen.update(names)
        clean[category] = set(names)
    _require(seen, "empty vocabulary")
    return clean


# --------------------------------------------------------------------------
# Caller-supplied specification.  Nothing is trusted from the archive header:
# the header must reproduce this independently supplied spec exactly.
# --------------------------------------------------------------------------

class _Spec:
    def __init__(self, plan, entries, profiles, labels, prepared):
        _require(type(plan) is Plan, "plan must be a pod Plan")
        _require(plan.role in ("tag", "search"),
                 "reuse_only replay applies to tag/search archives only")
        rebuilt = Plan(**asdict(plan))
        _require(rebuilt == plan, "plan does not revalidate")
        _require(type(entries) is tuple and entries
                 and all(type(e) is Original for e in entries),
                 "entries must be a nonempty tuple of Original")
        try:
            check_manifest(plan, entries)
        except ValueError as exc:
            raise ReplayError("plan/manifest composition mismatch") from exc
        _require(type(profiles) is tuple and profiles
                 and all(type(p) is dict for p in profiles),
                 "profiles must be a nonempty tuple of dicts")
        _require(plan.role == "search" or len(profiles) == 1,
                 "tag archives carry exactly one profile")
        _require(plan.profiles_sha256 == digest(list(profiles)),
                 "profiles pin mismatch")
        self.plan, self.entries, self.raw_profiles = plan, entries, profiles
        self.profiles = [_validate_profile(p) for p in profiles]
        for profile in self.profiles:
            for detector in profile["detectors"]:
                _require(not detector["enabled"]
                         or (detector["kind"] == "yolo"
                             and detector["name"].lower() in ("person", "face")),
                         "only enabled YOLO person/face detectors are archived")
        self.labels = _check_labels(labels)
        self.vocabulary = plan.vocabulary_sha256
        _require(prepared is None or type(prepared) is dict,
                 "prepared must map refs to identity facts or be None")
        self.prepared = prepared

    def header(self, schema=SCHEMA):
        return {"schema": schema, "plan": asdict(self.plan),
                "entries": [asdict(e) for e in self.entries],
                "profiles": list(self.raw_profiles)}


# --------------------------------------------------------------------------
# Bounded streaming reader with an independent whole-file pin.
# --------------------------------------------------------------------------

def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON object key")
    return result


def _finite_float(text):
    value = float(text)
    _require(math.isfinite(value), "non-finite number in archive")
    return value


def _reject_constant(text):
    raise ReplayError(f"non-finite constant in archive: {text}")


def _strict(left, right):
    """archive_stream.exact with the consumer's own error type."""
    try:
        exact(left, right)
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError("archive values are not strictly bound") from exc


def _loads(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique,
                      parse_float=_finite_float,
                      parse_constant=_reject_constant)


class _Reader:
    def __init__(self, stream):
        self._stream = stream
        self._sha = hashlib.sha256()
        self.size = 0

    def readline(self, limit=-1):
        data = self._stream.readline(limit)
        _require(type(data) is bytes, "archive source must be binary")
        self._sha.update(data)
        self.size += len(data)
        return data

    def read(self, count=-1):
        data = self._stream.read(count)
        _require(type(data) is bytes, "archive source must be binary")
        self._sha.update(data)
        self.size += len(data)
        return data

    def verify_pin(self, expected_sha256, expected_size):
        if expected_sha256 is not None:
            _require(is_hex(expected_sha256, 64)
                     and self._sha.hexdigest() == expected_sha256,
                     "archive byte pin mismatch")
        if expected_size is not None:
            _require(type(expected_size) is int and expected_size >= 0
                     and self.size == expected_size,
                     "archive size pin mismatch")


# A parsed record is distinguished from clean EOF by this sentinel: a JSON
# ``null`` line is a (invalid) record, never the end of the archive.
_EOF = object()


def _read_record(reader, memory):
    """One bounded v1 JSONL line as a dict, ``_EOF`` at clean EOF."""
    data = bytearray()
    while True:
        chunk = reader.readline(65536)
        if not chunk:
            if not data:
                return _EOF
            raise ReplayError("truncated archive line")
        _require(len(data) + len(chunk) <= MAX_LINE, "archive line too large")
        data.extend(chunk)
        if chunk.endswith(b"\n"):
            break
        if len(data) % MIB == 0:
            memory(len(data) + MIB)
    memory(len(data) * 24)
    try:
        record = _loads(bytes(data))
    except ReplayError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReplayError("invalid archive JSON line") from exc
    _require(type(record) is dict, "archive record must be an object")
    return record


def _v1_records(source, memory, expected_sha256, expected_size):
    """v1 byte source -> record iterator.

    The whole-file byte pin is verified when the iterator is exhausted;
    the record consumer always exhausts it (tail + one extra probe), so a
    pin mismatch refuses the series before anything is emitted.
    """
    with _source(source) as reader:
        while True:
            record = _read_record(reader, memory)
            if record is _EOF:
                break
            yield record
        reader.verify_pin(expected_sha256, expected_size)


def _source(source):
    """Yield a _Reader for one pass; paths are opened once, streams rewound."""
    from contextlib import contextmanager

    @contextmanager
    def opened():
        if isinstance(source, (str, Path)):
            path = Path(source)
            _require(path.is_file() and not path.is_symlink(),
                     "archive path must be a regular file")
            with path.open("rb") as stream:
                yield _Reader(stream)
        else:
            _require(hasattr(source, "readline") and hasattr(source, "seek"),
                     "archive source must be a path or a seekable binary stream")
            try:
                seekable = bool(source.seekable()) if hasattr(source, "seekable") else True
            except Exception:
                seekable = False
            _require(seekable, "archive stream must be seekable for reuse_only")
            source.seek(0)
            yield _Reader(source)

    return opened()


def _chain(primary, cleanup):
    """Re-raise the primary with the cleanup failure as ``__cause__``.

    The cleanup error is typically raised while the primary was already
    being handled, so its implicit ``__context__`` points back at the
    primary; with ``__cause__`` set that would leave a circular chain.
    The back-cycle is broken explicitly and both links stay intact:
    ``primary.__cause__`` is the cleanup error and the cleanup error no
    longer references the primary.
    """
    if cleanup is not None and cleanup is not primary:
        if cleanup.__context__ is primary:
            cleanup.__context__ = None
        raise primary from cleanup
    raise primary


def _receipt(receipt, plan):
    """Validate the mandatory external archive receipt."""
    _require(type(receipt) is dict and set(receipt) == RECEIPT_KEYS,
             "archive receipt must be the producer's published "
             "{schema, archive, sha256, size} record")
    _require(receipt["schema"] in (V1, V2),
             f"archive receipt schema must be {V1!r} or {V2!r}")
    _require(type(receipt["archive"]) is str and receipt["archive"] == plan.sha256,
             "archive receipt does not bind the supplied plan")
    _require(is_hex(receipt["sha256"], 64) and type(receipt["size"]) is int
             and receipt["size"] > 0,
             "archive receipt pins are malformed")
    return receipt


def _resolve_source(source, memory, expected_sha256, expected_size):
    """Return ``(records_factory, schema, charge_records)`` for one pass.

    Two explicit source kinds exist, and they are never confused:

    - the trusted v2 adapter ``wdv3_server.archive_stream.PodRecords``:
      it verifies block framing, section hashes, file identity and its own
      transport pins (``expected_sha256``/``expected_size``) before any
      record is exposed, and yields verified records; byte pins are refused
      here because the transport pin belongs to the adapter;
    - a v1 path / seekable binary stream of JSONL bytes (schema SCHEMA);
      whole-file byte pins apply to this kind only.

    Any other object that merely carries a ``records()`` method is refused:
    the v2 seam accepts only the one trusted adapter, and schemas are never
    guessed across the seam.
    """
    records = getattr(source, "records", None)
    if callable(records):
        _require(type(source) is PodRecords,
                 "record source must be the trusted "
                 "wdv3_server.archive_stream.PodRecords adapter")
        _require(source.schema == V2, "trusted adapter must declare the v2 schema")
        _require(expected_sha256 is None and expected_size is None,
                 "byte pins require a v1 byte source, not a record source")
        return records, V2, True
    charge = memory if memory is not None else (lambda _n: None)
    return (lambda: _v1_records(source, charge, expected_sha256,
                                expected_size), SCHEMA, False)


def _bind(source, plan, receipt, memory):
    """Bind the source to the mandatory external archive receipt."""
    receipt = _receipt(receipt, plan)
    if type(source) is PodRecords:
        _require(receipt["schema"] == V2
                 and receipt["sha256"] == source.expected_sha256
                 and receipt["size"] == source.expected_size,
                 "archive receipt does not match the trusted adapter's "
                 "transport pins")
        factory, schema, charge = _resolve_source(source, memory, None, None)
    else:
        _require(receipt["schema"] == V1,
                 "a non-adapter source replays only v1 archives")
        factory, schema, charge = _resolve_source(source, memory,
                                                  receipt["sha256"],
                                                  receipt["size"])
    return factory, schema, charge


# --------------------------------------------------------------------------
# Private disk spool of verified rows.
# --------------------------------------------------------------------------

STATE_ROOT = Path("/state")


def _pod_profile():
    """The linux-cuda-v1 profile, decided before any tempfile call.

    The image declares ``TMPDIR=/state`` exactly; the scratch root is the
    fixed ``STATE_ROOT`` constant (substitutable in tests).  Neither
    ``gettempdir()`` (its fallback and cache must not choose the mode) nor
    an arbitrary path that merely ends in ``state`` activates the
    profile.
    """
    if os.environ.get("TMPDIR") != "/state":
        return None
    return STATE_ROOT


def _pod_scratch(root, plan, expected_size):
    """The operator-prepared ``<root>/<plan.sha256>/export`` scratch parent.

    The linux-cuda-v1 image runs with a read-only rootfs and TMPDIR=/state:
    the only writable mount is the role's private /state volume, and the
    lifecycle prepares exactly ``/state/<plan.sha256>/export`` for this
    plan (validated by the operator binding).  The path is derived from
    the plan and the declared root, never from archive content or JSON.

    The whole private chain (root -> plan directory -> export) is
    verified: real safe paths without symlinks, the same volume between
    consecutive directories (``runtime.same_storage``), private mode and
    owner of the runtime user (posix).  Disk space is checked against the
    declared expectation with the runtime reserve (ENOSPC -> refusal),
    and a private scratch directory is created inside the export with an
    explicit ``dir`` argument -- no fallback to TMPDIR or anywhere else.
    Only the scratch directory is ever removed, never the export.
    """
    from .runtime import check_space, same_storage

    _require(isinstance(root, Path) and root.is_absolute(),
             "the /state profile needs an absolute root")
    _require(root.is_mount(),
             "the /state root must be a mounted private volume")
    workspace = root / plan.sha256 / "export"
    chain = [root, workspace.parent, workspace]
    for directory in chain:
        _require(directory.is_dir() and not directory.is_symlink()
                 and directory.resolve() == directory,
                 "prepared /state/<plan.sha256>/export chain is missing "
                 "or unsafe")
    for parent, child in zip(chain, chain[1:]):
        same_storage(parent, child)
    if os.name == "posix":
        euid = os.geteuid()
        for directory in chain:
            mode = directory.stat().st_mode
            _require(mode & 0o077 == 0 and directory.stat().st_uid == euid,
                     "prepared /state chain must be private directories "
                     "of the runtime user")
    _require(type(expected_size) is int and expected_size >= 0,
             "spool size expectation is malformed")
    check_space(workspace, expected_size)
    return Path(tempfile.mkdtemp(prefix="wdv3-replay-", dir=workspace))


class _Spool:
    """Private temporary disk spool of verified archive rows.

    One canonical JSON line per verified row (terminator included in the
    line limit), written incrementally into a fresh private directory and
    removed on close.  After the acceptance pass the source is never
    reopened: consumers (missing-crops scan, replay output) read only
    this spool of already-verified records.

    Memory is charged before every allocation-heavy step: before a chunk
    is materialized as bytes, and before parsing a spool line while its
    frame accumulates.  Disk space is reserved before the first write
    and before every next interval (the whole interval, or the smaller
    actually expected remainder, on top of the runtime reserve),
    accounting for the incoming block and the stream buffer, and
    verified again after the final flush.  ``close()`` is idempotent and
    deterministic, nothing is silently ignored: directory removal
    failures propagate (a missing directory is already clean).
    """

    def __init__(self, memory, plan=None, expected_size=None):
        import shutil
        import tempfile

        self._memory = memory if memory is not None else (lambda _n: None)
        self._shutil = shutil
        self._closed = False
        self.rows = 0
        self._volume = 0
        self._expected_size = expected_size
        # The first block triggers the interval reservation before any
        # byte is written.
        self._next_disk_check = 0
        # The profile is decided before any tempfile call: exactly
        # declared TMPDIR=/state, fixed STATE_ROOT constant, no
        # gettempdir fallback or cache, no name-based guessing.
        profile = _pod_profile()
        if plan is not None and profile is not None:
            # linux-cuda-v1: read-only rootfs, TMPDIR=/state is the only
            # writable mount; the scratch lives inside the prepared
            # per-plan export, never falling back to TMPDIR.
            self._dir = _pod_scratch(profile, plan, expected_size)
        else:
            self._dir = Path(tempfile.mkdtemp(prefix="wdv3-replay-"))
            try:
                from .runtime import private_directory

                private_directory(self._dir)
            except BaseException as primary:
                cleanup = None
                try:
                    self._remove_dir()
                except BaseException as exc:
                    cleanup = exc
                _chain(primary, cleanup)
        try:
            self._path = self._dir / "verified.jsonl"
            self._stream = self._path.open("wb")
        except BaseException as primary:
            cleanup = None
            try:
                self._remove_dir()
            except BaseException as exc:
                cleanup = exc
            _chain(primary, cleanup)

    def _remove_dir(self):
        try:
            self._shutil.rmtree(self._dir)
        except FileNotFoundError:
            pass   # already clean

    _LINE_LIMIT = 2 * MAX_LINE
    _DISK_CHECK_BYTES = 16 * MIB

    def put(self, index, row):
        record = {"index": index, "profile": row["profile"], "raw": row["raw"],
                  "stages": row["stages"], "rgb_sha256": row["rgb_sha256"]}
        # Incremental encoding: the LINE counter is per row and bounds the
        # encoded length chunk by chunk (no unbounded row is ever encoded
        # whole); the VOLUME counter is cumulative across rows and only
        # drives the disk reservations.  Memory is charged before the
        # chunk is materialized as bytes (UTF-8 expands at most 4x per
        # character); the line boundary reserves one byte for the line
        # feed, so write and read enforce one and the same count.
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False,
                                   sort_keys=True, separators=(",", ":"))
        line_bytes = 0
        for chunk in encoder.iterencode(record):
            self._memory(4 * len(chunk) + 64)
            data = chunk.encode("utf-8")
            line_bytes += len(data)
            _require(line_bytes <= self._LINE_LIMIT - 1,
                     "spool line too large")
            if self._volume + len(data) > self._next_disk_check:
                self._reserve(len(data))
            self._stream.write(data)
            self._volume += len(data)
        # The line feed is part of the line: it stays inside the same
        # boundary and the same disk reservation.
        if self._volume + 1 > self._next_disk_check:
            self._reserve(1)
        self._memory(64)
        self._stream.write(b"\n")
        self._volume += 1
        self.rows += 1

    def _reserve(self, incoming):
        """Reserve the next disk interval before the next write.

        The reservation covers the whole next interval, or the smaller
        actually expected remainder of the declared archive size, or the
        incoming oversized block — always on top of the runtime reserve
        and with the stream buffer accounted.  Once the declared
        expectation is exhausted the full-interval cadence continues, so
        no stat is made per token.  Never a stat per token otherwise.
        """
        import io

        from .runtime import check_space

        left = max(0, (self._expected_size or 0) - self._volume)
        need = min(self._DISK_CHECK_BYTES, left) if left else self._DISK_CHECK_BYTES
        need = max(need, incoming)
        check_space(self._dir, need + io.DEFAULT_BUFFER_SIZE)
        self._next_disk_check = self._volume + need

    def _read_bounded_line(self, stream, base):
        """One spool line in bounded blocks with a verified length.

        No unbounded readline: every block is capped, and the charge for
        keeping it covers the accumulated line buffer, the previously
        parsed profile rows of this frame and the previously yielded
        frame still held by the consumer (``base``).  Clean EOF between
        groups returns ``None``; a truncated line is a damaged spool.
        The line is returned as the accumulated buffer itself, without a
        copying materialization.
        """
        data = bytearray()
        first = True
        while True:
            chunk = stream.readline(65536)
            if not chunk:
                _require(first and not data, "private spool is damaged")
                return None
            first = False
            self._memory(len(chunk) * 2 + base + len(data))
            data.extend(chunk)
            _require(len(data) <= self._LINE_LIMIT, "private spool is damaged")
            if chunk.endswith(b"\n"):
                return data

    def frames(self, profiles_count):
        """Yield verified ``{index, rows}`` frames in original order.

        The group count is exact: ``self.rows`` must be divisible by
        ``profiles_count`` and exactly that many groups are read, so a
        lost whole group (clean EOF at a group boundary), an extra group
        or a duplicated/reordered index is refused, and the spool must
        end exactly after the last group.  Rows are read group by group:
        the next frame is read only after the previous one was yielded,
        so no line of the following frame is read or parsed before the
        consumer received the current one.
        """
        _require(type(profiles_count) is int and profiles_count > 0,
                 "spool group size is malformed")
        _require(type(self.rows) is int and self.rows >= 0
                 and self.rows % profiles_count == 0,
                 "private spool is damaged")
        groups_expected = self.rows // profiles_count
        self._stream.flush()
        # The final flush is on disk: verify the runtime reserve itself,
        # not a reservation for the no-longer-needed remainder.
        from .runtime import check_space

        check_space(self._dir, 0)
        held = 0
        with self._path.open("rb") as stream:
            for group_index in range(groups_expected):
                rows, retained = [], 0
                for position in range(profiles_count):
                    data = self._read_bounded_line(stream, held + retained)
                    _require(data is not None, "private spool is damaged")
                    self._memory(len(data) * 24 + held + retained)
                    record = _loads(data)
                    _require(type(record) is dict
                             and type(record["index"]) is int
                             and type(record["profile"]) is int
                             and type(record["raw"]) is dict
                             and type(record["stages"]) is list
                             and type(record["rgb_sha256"]) is str,
                             "private spool is damaged")
                    _require(record["index"] == group_index
                             and record["profile"] == position,
                             "private spool is damaged")
                    retained += len(data) * 24
                    rows.append(record)
                held = retained
                yield {"index": group_index, "rows": rows}
            _require(stream.read(1) == b"", "private spool is damaged")

    def close(self):
        """Idempotent deterministic cleanup; failures propagate.

        Both the stream close and the directory removal are attempted;
        the first failure is raised and the second one chained to it,
        never silently ignored and never masking the other.
        """
        if self._closed:
            return
        self._closed = True
        stream = getattr(self, "_stream", None)
        self._stream = None
        first = second = None
        if stream is not None:
            try:
                stream.close()
            except BaseException as exc:
                first = exc
        try:
            self._remove_dir()
        except BaseException as exc:
            second = exc
        if first is None:
            first = second
        elif second is not None and second is not first:
            first.__cause__ = first.__cause__ or second
        if first is not None:
            raise first


def _spool_frames(spool, spec):
    frames = 0
    for frame in spool.frames(len(spec.profiles)):
        _require(type(frame["index"]) is int
                 and 0 <= frame["index"] < len(spec.entries),
                 "private spool is damaged")
        _require(len(frame["rows"]) == len(spec.profiles)
                 and all(row["profile"] == j
                         for j, row in enumerate(frame["rows"])),
                 "private spool is damaged")
        frames += 1
        yield {"index": frame["index"], "entry": spec.entries[frame["index"]],
               "rows": frame["rows"]}
    _require(frames == len(spec.entries), "private spool is damaged")


# --------------------------------------------------------------------------
# Per-row independent verification (stage keys, payloads, views, scores),
# mirroring the accepted archive checks from the stock primitives and never
# weaker than the Manager admission (manager.pod_archive_check).
# --------------------------------------------------------------------------

def _probability(value):
    _require(type(value) in (float, int) and 0 <= value <= 1,
             "score outside [0, 1]")


def _scores(raw, result, labels):
    _require(type(raw) is dict and type(result) is dict,
             "score record must be an object")
    values = {}
    for category in CATEGORIES:
        _require(category in raw and type(raw[category]) is dict
                 and set(raw[category]) == labels[category],
                 "score dictionary does not match the vocabulary")
        for score in raw[category].values():
            _probability(score)
        values[category] = raw[category]
    _require(result.get("raw_scores") == values,
             "filtered raw_scores do not match archived scores")
    decisions = result.get("decisions")
    _require(type(decisions) is dict and set(decisions) == {"general", "character"},
             "filtered decisions missing")
    for category in ("general", "character"):
        _require(type(decisions[category]) is dict
                 and labels[category] <= decisions[category].keys(),
                 "decisions do not cover the vocabulary")
        for tag, item in decisions[category].items():
            _require(type(tag) is str and tag and type(item) is dict
                     and item.get("status") in ("accepted", "rejected")
                     and item.get("reason"),
                     "filtered decision record invalid")
            _probability(item.get("score"))
    return values


def _view_for(box, size, settings, rgb):
    _require(type(box) is list and len(box) == 4
             and all(type(n) in (int, float) for n in box),
             "invalid region bbox")
    x, y, right, bottom = box
    _require(0 <= x < right <= size[0] and 0 <= y < bottom <= size[1],
             "region bbox outside frame")
    try:
        pixel_box, (window, bounds, target, pad) = _region_window(box, size, settings)
    except ReplayError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ReplayError("region view is not reproducible") from exc
    a, b, c, d = bounds
    view = dict(settings, mode="bbox", padding_px=list(pad), crop_bbox=bounds,
                offset=[-window[0], -window[1]], transform_version=2,
                fingerprint="", window=window, target_size=list(target),
                destination_offset=[a - window[0], b - window[1]],
                fill_px=[a - window[0], b - window[1],
                         window[2] - c, window[3] - d])
    view["fingerprint"] = digest(
        [rgb, dict(image_size=size, bbox=pixel_box(box)), None, view])
    return view


def _check_stage(stage, kind, model, inputs, payload, seen):
    _require(type(stage) is dict
             and set(stage) <= STAGE_BASE_KEYS | {"source", "parents"}
             and STAGE_BASE_KEYS <= set(stage)
             and (("parents" in stage) == (kind == "wd_crop")),
             "stage record shape mismatch")
    key = _computation_key(kind, dict(inputs=inputs, dependencies=[], model=model))
    _require(stage["stage"] == kind and stage["computation_key"] == key
             and stage["inputs"] == inputs, "stage computation key mismatch")
    pub = stage["publication"]
    _require(type(pub) is dict and set(pub) == {"run_id", "publication_id", "generation"}
             and is_hex(pub["run_id"], 32) and is_hex(pub["publication_id"], 32)
             and type(pub["generation"]) is int and pub["generation"] > 0,
             "stage publication pin mismatch")
    artifact = _content_hash(dict(schema_version=1, computation_key=key, stage=kind,
                                  **pub, dependencies=[], blobs={}, payload=payload))
    # Exact producer order, not a loose membership check: the first
    # execution of a stage key within a frame is "computed", every later
    # one (later profile of the same frame) is "reused".  Checked before
    # the key is recorded, like the Manager admission does.
    _require(stage["status"] == ("reused" if key in seen else "computed"),
             "stage status does not match the producer order")
    _require(stage["artifact_id"] == artifact
             and seen.setdefault(key, artifact) == artifact,
             "stage artifact pin mismatch")
    return key


def _expected_source_row(detector, model_path):
    config = _detector_config()(
        detector["name"], model_path, confidence=detector["confidence"],
        classes=list(detector["classes"]),
        wd_view=dict(schema_version=1, **detector["wd_view"]),
        **{key: deepcopy(value) for key, value in detector["rules"].items()})
    return config.to_dict()


def _weights_identity(identity):
    """Producer identity contract (Scripts.inference_plan.model_identity).

    Reuses the shared clean archive-semantics module (the Manager
    admission delegates to the same functions), so the two gates cannot
    drift: a resolved identity always carries a file digest map and the
    derived weights hash over its weight files.  The module signals
    malformed or mismatched identities with ``ValueError``; replay keeps
    its own refusal type.
    """
    from .archive_semantics import weights_identity

    try:
        weights_identity(identity)
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError(
            f"model identity does not satisfy the producer contract: {exc}"
        ) from exc


def _verify_row(row, entry, profile, labels, vocabulary, seen, expected,
                prepared, weights, profile_index):
    _require(type(row) is dict and set(row) == ROW_KEYS, "archive row shape mismatch")
    _require(type(row["index"]) is int and type(row["profile"]) is int
             and (row["index"], row["profile"]) == expected,
             "archive row order mismatch")
    facts, rgb = row["identity"], row["rgb_sha256"]
    _require(type(facts) is dict and set(facts) == IDENTITY_KEYS,
             "identity facts shape mismatch")
    size = [facts["width"], facts["height"]]
    _require(all(type(n) is int for n in size)
             and sorted(size) == sorted((entry.width, entry.height)),
             "identity size mismatch")
    _require(is_hex(rgb, 64) and is_hex(facts["pixel_sha256"], 64),
             "identity hash mismatch")
    _require(facts == dict(ref=entry.ref, image_sha256=entry.image_sha256,
                           size=entry.size, width=size[0], height=size[1],
                           pixel_sha256=facts["pixel_sha256"],
                           format=FORMATS[entry.ext], status="verified"),
             "identity does not match the manifest entry")
    if prepared is not None:
        _require(entry.ref in prepared and type(prepared[entry.ref]) is dict
                 and facts == prepared[entry.ref],
                 "identity does not match prepared receipt")
    pixels = _computation_key(
        "pixels", dict(size=size, mode="RGB", pixels=rgb,
                       decode="exif-rgb-white-alpha-v1"))
    raw, result = row["raw"], row["result"]
    _require(type(raw) is dict and set(raw) == {"model", "frames"}
             and type(result) is dict, "raw/result shape mismatch")
    frames = raw["frames"]
    _require(type(frames) is list and len(frames) == 1, "raw must hold one frame")
    frame, = frames
    _require(type(frame) is dict
             and {"image_id", "pixel_identity", "image_size", "full_image",
                  "detectors", "source_settings", "geometry"} <= set(frame)
             and not (_PATH_KEYS | _MASK_KEYS) & set(frame),
             "raw frame carries rasters/paths or lacks required fields")
    model = raw["model"]
    _require(type(model) is dict
             and {"identity", "categories", "labels_count", "labels_sha256"}
             <= set(model), "model metadata incomplete")
    wd = model["identity"]
    _require(type(wd) is dict and type(wd.get("files")) is dict
             and {"weights", "selected_tags.csv"} <= set(wd["files"]),
             "WD identity incomplete")
    _weights_identity(wd)
    _require(wd["files"]["selected_tags.csv"] == vocabulary
             and is_hex(wd["files"]["weights"], 64),
             "WD identity does not match the vocabulary pin")
    _require(profile["tagger"]["weights_sha256"] in (None, wd["files"]["weights"])
             and profile["tagger"]["labels_sha256"] in (None, vocabulary),
             "profile tagger pins mismatch")
    categories = {k: sorted(v) for k, v in labels.items()}
    _require(model["categories"] == categories
             and model["labels_sha256"] == _evidence_hash(categories)
             and model["labels_count"] == sum(map(len, labels.values())),
             "model dictionary mismatch")
    _strict(result["model"], model)
    _require(frame["image_id"] == _evidence_hash([rgb, size]),
             "frame image_id does not bind the archived pixels")
    _require(frame["pixel_identity"] == pixels, "frame pixel identity mismatch")
    _strict(frame["image_size"], size)
    _require(not any(k in result for k in _PATH_KEYS),
             "result carries local paths")
    for key in ("image_size", "image_id", "pixel_identity", "geometry",
                "source_settings"):
        _require(key in result, "result does not bind the raw frame")
        _strict(result[key], frame[key])
    _require(type(frame["geometry"]) is dict
             and type(frame["geometry"].get("yolo")) is list,
             "frame geometry incomplete")
    settings = result.get("settings")
    _require(type(settings) is dict
             and {"full_image", "detectors", "settings", "decisions",
                  "merged_tags"} <= set(result)
             and type(result["full_image"]) is dict
             and type(result["detectors"]) is dict
             and type(result["decisions"]) is list
             and type(result["merged_tags"]) is dict,
             "result frame incomplete")
    _require(settings.get("options") == _policy_options(profile)
             and result["stage"] == "results", "result policy mismatch")
    _strict(settings["sources"], frame["source_settings"])
    _require(type(row["caption"]) is str
             and not frame["geometry"].get("sam")
             and row["caption"] == _stock_caption(result["merged_tags"]),
             "caption/geometry mismatch")
    detectors = [d for d in profile["detectors"] if d["enabled"]]
    names = [d["name"] for d in detectors]
    _require(type(frame["detectors"]) is dict and set(names) == set(frame["detectors"])
             and type(result.get("detectors")) is dict
             and set(names) == set(result["detectors"]),
             "detector sets mismatch")
    _require(type(frame["source_settings"]) is list
             and len(frame["source_settings"]) == len(detectors)
             and len(frame["geometry"]["yolo"]) == len(detectors),
             "source settings/geometry count mismatch")
    full_scores = _scores(frame["full_image"], result["full_image"], labels)
    stages = row["stages"]
    _require(type(stages) is list and all(type(s) is dict for s in stages)
             and len({s.get("computation_key") for s in stages}) == len(stages),
             "stage list mismatch")
    full_rows = [s for s in stages if s.get("stage") == "wd_full"]
    _require(len(full_rows) == 1, "exactly one wd_full stage is required")
    full, = full_rows
    _require(full.get("source") is None, "wd_full stage source invalid")
    _check_stage(full, "wd_full", wd, dict(pixels=pixels), full_scores, seen)
    geometries = [s for s in stages if s.get("stage") == "yolo_geometry"]
    crops = [s for s in stages if s.get("stage") == "wd_crop"]
    _require(len(stages) == 1 + len(geometries) + len(crops),
             "unexpected stage kinds")
    parents, area = {}, 0
    pairs = list(zip(detectors, frame["source_settings"],
                     frame["geometry"]["yolo"], geometries, strict=True))
    for detector, source, geometry, stage in pairs:
        name = detector["name"]
        _require(name == source.get("name") == geometry.get("name")
                 and source.get("wd_view") == dict(schema_version=1,
                                                   **detector["wd_view"])
                 and all(source.get(k) == geometry.get(k) == detector[k]
                         for k in ("confidence", "classes")),
                 "detector settings mismatch")
        expected_row = _expected_source_row(detector, source.get("model_path", ""))
        _require(set(source) == set(expected_row)
                 and all(source[k] == value for k, value in expected_row.items()
                         if k != "model_path"),
                 "source rules do not match the archived profile")
        _require(type(source.get("model_path")) is str,
                 "source model_path must be a string")
        _require(stage.get("source") == name, "geometry stage source mismatch")
        detector_identity = geometry.get("model_identity")
        _require(type(detector_identity) is dict
                 and type(detector_identity.get("files")) is dict,
                 "detector identity incomplete")
        _weights_identity(detector_identity)
        _require(is_hex(detector_identity["files"].get("weights"), 64),
                 "detector identity incomplete")
        _require(detector["model_sha256"]
                 in (None, detector_identity["files"]["weights"]),
                 "detector identity does not match the archived pin")
        # Real weights of the verified rows are the matching pin: the same
        # detector name must not change weights between frames of a profile.
        real = detector_identity["files"]["weights"]
        _require(weights.setdefault((profile_index, name), real) == real,
                 "detector weights change between frames of a profile")
        params = {k: detector[k] for k in ("confidence", "classes", "kind")}
        rows, regions = frame["detectors"][name], []
        _require(type(rows) is list, "detector region list mismatch")
        for i, (region, filtered) in enumerate(
                zip(rows, result["detectors"][name], strict=True)):
            _require(type(region) is dict
                     and {"region_id", "class_id", "confidence", "bbox", "view",
                          "general", "character", "ratings"} <= set(region)
                     and not (_MASK_KEYS | {"image_png"}) & set(region)
                     and not any(k in filtered for k in _MASK_KEYS),
                     "region record carries rasters or lacks fields")
            _require(type(region["region_id"]) is int and region["region_id"] == i
                     and type(region["class_id"]) is int
                     and region["class_id"] in detector["classes"],
                     "region identity mismatch")
            _probability(region["confidence"])
            view = _view_for(region["bbox"], size, detector["wd_view"], rgb)
            _require(digest(region["view"]) == digest(view), "region view mismatch")
            area += math.prod(view["target_size"])
            _require(area <= 80_000_000, "region windows exceed the admission bound")
            box = {k: region[k] for k in ("region_id", "class_id", "confidence", "bbox")}
            _require(all(filtered.get(k) == value
                         for k, value in dict(box, view=view).items()),
                     "filtered region binding mismatch")
            regions.append(box)
            parents[(stage["computation_key"], i)] = (
                view["fingerprint"], _scores(region, filtered, labels))
        _check_stage(stage, "yolo_geometry", detector_identity,
                     dict(pixels=pixels, geometry=params),
                     dict(regions=regions), seen)
    checked = {}
    for crop in crops:
        _require(crop.get("source") is None and type(crop.get("parents")) is list
                 and crop["parents"] and is_hex(crop["inputs"].get("pixels"), 64),
                 "crop stage shape mismatch")
        for parent in crop["parents"]:
            _require(type(parent) is dict and set(parent) == {"geometry", "region"}
                     and type(parent["region"]) is int, "crop parent mismatch")
            fingerprint, payload = parents.pop(
                (parent["geometry"], parent["region"]), (None, None))
            _require(fingerprint is not None, "crop parent is unknown")
            # One computed crop stage may serve several regions that share
            # its window: the producer status is checked exactly once per
            # stage, and every further parent is bound by the same
            # (fingerprint, payload) pair, like the Manager admission does.
            key = crop["computation_key"]
            if key not in checked:
                _check_stage(crop, "wd_crop", wd,
                             dict(pixels=crop["inputs"]["pixels"],
                                  crop_policy=fingerprint), payload, seen)
                checked[key] = fingerprint, _content_hash(payload)
            else:
                _require(checked[key] == (fingerprint, _content_hash(payload)),
                         "shared crop stage does not bind its parents")
    _require(not parents, "crop parent left unconsumed")
    # Every local filter decision must be accounted in the decision log,
    # exactly like the Manager admission does.
    pending = {(name, record.get("region_id"), category, tag)
               for name, records in {"full": [result["full_image"]],
                                     **result["detectors"]}.items()
               for record in records
               for category in ("general", "character")
               for tag in record["decisions"][category]}
    for item in result.get("decisions", []):
        _require(type(item) is dict and item.get("source")
                 in ("full", "manual_rule", *names)
                 and item.get("status") in ("accepted", "rejected")
                 and item.get("reason")
                 and item.get("category") in ("general", "character")
                 and type(item.get("tag")) is str and item["tag"],
                 "decision record invalid")
        if item["source"] in names:
            _require(type(item.get("region_id")) is int
                     and 0 <= item["region_id"] < len(frame["detectors"][item["source"]]),
                     "decision region invalid")
        else:
            _require(item.get("region_id") is None, "decision region invalid")
        if item["source"] != "manual_rule":
            key = (item["source"], item["region_id"], item["category"], item["tag"])
            _require(key in pending, "decision record does not match any filter")
            pending.discard(key)
    _require(not pending, "filtered decisions are not fully accounted")
    try:
        parity = _frame_signature(result)
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError("archived result is not signable") from exc
    _require(parity == row["parity"], "parity signature mismatch")
    # Independent reproduction with the stock filter/assembly path.  This is
    # the admission the metadata checker deliberately does not perform.
    ops = _ops()
    try:
        rebuilt = ops.apply_filters(ops.Bundle.pack("evidence", raw),
                                    _policy_options(profile)).data()["frames"][0]
        rebuilt_parity = _frame_signature(rebuilt)
    except ReplayError:
        raise
    except Exception as exc:
        raise ReplayError("stock filters refused the archived evidence") from exc
    if _canonical(rebuilt) != _canonical(result):
        differing = sorted(
            key for key in set(rebuilt) | set(result)
            if rebuilt.get(key) != result.get(key))
        raise ReplayError(
            "archived result is not reproduced by stock filters; differing "
            f"fields: {', '.join(differing[:8])}")
    _require(ops.formatted_text(rebuilt) == row["caption"], "caption mismatch")
    _require(rebuilt_parity == row["parity"], "parity mismatch")
    return (facts, rgb), wd


# --------------------------------------------------------------------------
# One verified pass: header, rows, tail, producer counters, EOF.
# --------------------------------------------------------------------------

class _Counts:
    """Stage-derived model-call expectation for one archived profile."""

    def __init__(self):
        self.full = self.geometry = self.crop = 0
        self.computed_wd = self.computed_yolo = 0
        self.paths = set()

    def count(self, stages, frame):
        for stage in stages:
            kind = stage["stage"]
            if kind == "wd_full":
                self.full += 1
            elif kind == "yolo_geometry":
                self.geometry += 1
            elif kind == "wd_crop":
                self.crop += 1
            else:
                continue
            if kind == "yolo_geometry":
                if stage["status"] == "computed":
                    self.computed_yolo += 1
            elif stage["status"] == "computed":
                self.computed_wd += 1
        for source in frame["source_settings"]:
            self.paths.add(source["model_path"])


def _reconcile_counters(tail_counts, counts):
    """Producer model-call counters must agree with the archived stages.

    The producer counts one image per *computed* WD stage and one call per
    *computed* YOLO geometry (reused stages are served from the frame's
    scratch store without a model call), and a pod archive never runs SAM:
    those inference counters are exact, per profile.  Load counters happen
    only on the direct forward path and only for weights not already warm
    in the shared series cache, so they are bounded, not exact: a WD load
    requires computed WD stages, and a YOLO load per profile cannot exceed
    that profile's own distinct detector files nor its computed YOLO calls
    (a warm Person plus a cold Face loads one file of two).  This mirrors
    the trusted adapter's own tail binding (archive_stream.counters_report)
    with the per-profile bounds the real producer cannot violate.
    """
    for j, (observed, expected) in enumerate(zip(tail_counts, counts)):
        _require(type(observed) is dict and set(observed) == set(COUNTER_KEYS)
                 and all(type(observed[k]) is int and observed[k] >= 0
                         for k in COUNTER_KEYS),
                 f"producer counters for profile {j} are not stock-shaped")
        _require(observed["wd_inference"] == expected.computed_wd
                 and observed["yolo_inference"] == expected.computed_yolo
                 and observed["sam_inference"] == 0,
                 f"producer counters for profile {j} disagree with the "
                 "computed archived stages")
        _require(observed["wd_load"] in (0, 1)
                 and (observed["wd_load"] == 0 or expected.computed_wd > 0),
                 f"producer WD load counter for profile {j} is not "
                 "series-consistent")
        _require(observed["yolo_load"] <= observed["yolo_inference"]
                 and observed["yolo_load"] <= len(expected.paths),
                 f"producer YOLO load counter for profile {j} exceeds the "
                 "loads the archived stages could require")


def _consume(factory, spec, schema, charge_records, memory, on_row):
    """One verified pass over the whole archive.

    Verifies the header, every row independently per profile, the tail,
    producer counters against the archived stages, and clean EOF (the v1
    byte pins are verified by the exhausted record iterator).  Verified
    rows are handed to ``on_row(index, row)`` (or dropped); nothing else is
    emitted, so no consumer can observe a partial series.  Returns pass
    statistics for the replay consumers.
    """
    charge = memory if memory is not None else (lambda _n: None)
    records = iter(factory())

    def take(what):
        try:
            record = next(records)
        except StopIteration:
            raise ReplayError(f"missing {what} record") from None
        except ReplayError:
            raise
        except ValueError as exc:
            # A trusted adapter's contract refusal (framing, hashes, tail
            # binding) is a replay refusal, not a foreign error type.
            raise ReplayError(
                f"the record source refused the archive: {exc}") from exc
        if charge_records:
            try:
                charge(len(_canonical(record)) * 24)
            except ReplayError:
                raise
            except Exception as exc:
                raise ReplayError("record is not JSON-serializable") from exc
        return record

    try:
        header = take("header")
        _require(type(header) is dict and header.get("schema") == schema
                 and digest(header) == digest(spec.header(schema)),
                 "archive header does not match the supplied plan/profiles")
        del header
        counts = [_Counts() for _ in spec.profiles]
        weights, model_pin, frames = {}, None, 0
        for index, entry in enumerate(spec.entries):
            seen, first = {}, None
            for j, profile in enumerate(spec.profiles):
                row = take(f"frame {index} profile {j}")
                identity, wd = _verify_row(row, entry, profile, spec.labels,
                                           spec.vocabulary, seen, (index, j),
                                           spec.prepared, weights, j)
                model = _content_hash(row["raw"]["model"])
                if model_pin is None:
                    model_pin = model
                _require(model == model_pin, "archive carries more than one WD model")
                counts[j].count(row["stages"], row["raw"]["frames"][0])
                if on_row is not None:
                    on_row(index, row)
                if j == 0:
                    first = (identity, wd)
                else:
                    _require(identity == first[0] and wd == first[1],
                             "frame rows disagree across profiles")
                del row
            frames += 1
            del seen, first
        tail = take("tail")
        _require(type(tail) is dict and set(tail) == {"end", "counters"}
                 and tail["end"] == spec.plan.sha256
                 and type(tail["counters"]) is list
                 and len(tail["counters"]) == len(spec.profiles),
                 "archive tail/counters mismatch")
        _reconcile_counters(tail["counters"], counts)
        try:
            extra = next(records, _EOF)
        except ReplayError:
            raise
        except ValueError as exc:
            raise ReplayError(
                f"the record source refused the archive: {exc}") from exc
        _require(extra is _EOF, "extra records after archive tail")
        del records, tail
    except BaseException:
        # A suspended record-source generator may hold the transport open;
        # release it so a refusal never leaks the adapter's file handle.
        close = getattr(records, "close", None)
        if callable(close):
            close()
        raise
    return {"frames": frames, "weights": weights}


# --------------------------------------------------------------------------
# Target resolution from the verified spool: filter/rule changes replay from
# archived stages; inference-part changes are refused with a missing-crops
# plan.  Compatibility is pinned to the real archived weights of the
# verified rows; a missing target pin is never a wildcard.
# --------------------------------------------------------------------------

def _tagger_signature(profile):
    tagger = profile["tagger"]
    return (_canonical([tagger["model"], tagger["weights_sha256"],
                        tagger["labels_sha256"], tagger["preprocess"]]))


def _target_config(detector, model_path):
    return _detector_config()(
        detector["name"], model_path, confidence=detector["confidence"],
        classes=list(detector["classes"]),
        wd_view=dict(schema_version=1, **detector["wd_view"]),
        **{key: deepcopy(value) for key, value in detector["rules"].items()})


class _Resolution:
    """One replay target against one verified archive."""

    def __init__(self, spec, target, weights):
        self.target = _validate_profile(target)
        self.tagger = _tagger_signature(self.target)
        self.missing = []   # profile-level reasons, expanded per frame later
        self.exact_profile = next(
            (j for j, profile in enumerate(spec.profiles)
             if profile == self.target), None)
        archived_taggers = [_tagger_signature(p) for p in spec.profiles]
        if self.tagger not in archived_taggers:
            self.missing.append({"kind": "wd_model", "reason": "tagger_mismatch"})
        for detector in self.target["detectors"]:
            if not detector["enabled"]:
                continue
            if detector["kind"] != "yolo" \
                    or detector["name"].lower() not in ("person", "face"):
                self.missing.append({"kind": "unsupported_detector",
                                     "reason": "sam_not_in_pod_archive"})

    def _full_match(self, name, spec, weights):
        """Archived profile fully serving one target detector, or None.

        A full match pins confidence/classes/wd_view and the real archived
        weights; a missing target pin resolves to those weights (reported
        with the replay output), it is never a wildcard.
        """
        detector = next(d for d in self.target["detectors"]
                        if d["enabled"] and d["name"] == name)
        for j, profile in enumerate(spec.profiles):
            if _tagger_signature(profile) != self.tagger:
                continue
            archived = next((d for d in profile["detectors"]
                             if d["enabled"] and d["name"] == name), None)
            if archived is None:
                continue
            real = weights[(j, name)]
            if (archived["confidence"] == detector["confidence"]
                    and archived["classes"] == detector["classes"]
                    and archived["wd_view"] == detector["wd_view"]
                    and (detector["model_sha256"] is None
                         or detector["model_sha256"] == real)):
                return j
        return None

    def choose(self, name, rows, spec, weights):
        """Deterministic archived profile for one detector on one frame.

        Falls back to a geometry-compatible instance with a different
        wd_view, which may stand in only where the archived instance
        detected no regions in this frame (verified during the
        missing-crops scan).
        """
        j = self._full_match(name, spec, weights)
        if j is not None:
            return j
        detector = next(d for d in self.target["detectors"]
                        if d["enabled"] and d["name"] == name)
        for j, profile in enumerate(spec.profiles):
            if _tagger_signature(profile) != self.tagger:
                continue
            archived = next((d for d in profile["detectors"]
                             if d["enabled"] and d["name"] == name), None)
            if archived is None:
                continue
            real = weights[(j, name)]
            if (archived["confidence"] == detector["confidence"]
                    and archived["classes"] == detector["classes"]
                    and archived["wd_view"] != detector["wd_view"]
                    and (detector["model_sha256"] is None
                         or detector["model_sha256"] == real)):
                _require(
                    not rows[j]["raw"]["frames"][0]["detectors"][name],
                    "padding-changed detector still has archived regions")
                return j
        return None


def _merged_frame(rows, resolution, spec, weights):
    """Assemble one raw frame from the archived rows a target draws on."""
    if resolution.exact_profile is not None:
        return deepcopy(rows[resolution.exact_profile]["raw"]["frames"][0])
    frames = [row["raw"]["frames"][0] for row in rows]
    model = rows[0]["raw"]["model"]
    _require(all(row["raw"]["model"] == model for row in rows),
             "frame rows disagree on the model")
    _require(all(f["pixel_identity"] == frames[0]["pixel_identity"]
                 and f["image_size"] == frames[0]["image_size"]
                 and f["image_id"] == frames[0]["image_id"]
                 and f["full_image"] == frames[0]["full_image"] for f in frames),
             "frame rows disagree on pixels or full scores")
    merged = deepcopy(frames[0])
    names = [d["name"] for d in resolution.target["detectors"] if d["enabled"]]
    settings, geometry, detectors = [], [], {}
    for name in names:
        j = resolution.choose(name, rows, spec, weights)
        _require(j is not None, "detector is not archived")
        source_frame = frames[j]
        settings.append(deepcopy(next(
            s for s in source_frame["source_settings"] if s["name"] == name)))
        geometry.append(deepcopy(next(
            g for g in source_frame["geometry"]["yolo"] if g["name"] == name)))
        detectors[name] = deepcopy(source_frame["detectors"][name])
    merged["source_settings"] = settings
    merged["geometry"] = dict(merged["geometry"], yolo=geometry)
    merged["detectors"] = detectors
    return merged


def _frame_entries(frame_view, spec, resolution, target_index, weights):
    """Missing-crops plan entries one verified frame owes this target.

    Crop-only needs (padding/wd_view changes under unchanged geometry) are
    per frame and per region: a frame where the archived instance detected
    no regions owes nothing, so an empty missing plan is never emitted.
    """
    entry, rows = frame_view["entry"], frame_view["rows"]
    base = {"index": frame_view["index"], "ref": entry.ref, "target": target_index}
    entries = [dict(base, **issue) for issue in resolution.missing]
    for detector in resolution.target["detectors"]:
        if not detector["enabled"]:
            continue
        name = detector["name"]
        if detector["kind"] != "yolo" or name.lower() not in ("person", "face"):
            continue   # already reported as unsupported at profile level
        if resolution._full_match(name, spec, weights) is not None:
            continue
        instances = [(j, d) for j, profile in enumerate(spec.profiles)
                     if _tagger_signature(profile) == resolution.tagger
                     for d in profile["detectors"]
                     if d["enabled"] and d["name"] == name]
        if not instances:
            entries.append(dict(base, kind="yolo_geometry", source=name,
                                reason="detector_absent",
                                confidence=detector["confidence"],
                                classes=list(detector["classes"])))
            continue
        same_geometry = [(j, d) for j, d in instances
                         if d["confidence"] == detector["confidence"]
                         and d["classes"] == detector["classes"]
                         and (detector["model_sha256"] is None
                              or detector["model_sha256"] == weights[(j, name)])]
        if not same_geometry:
            j0, _old = instances[0]
            frame = rows[j0]["raw"]["frames"][0]
            identity = next(g["model_identity"] for g in frame["geometry"]["yolo"]
                            if g["name"] == name)
            key = None
            if detector["model_sha256"] in (None, weights[(j0, name)]):
                key = _computation_key(
                    "yolo_geometry",
                    dict(inputs=dict(
                        pixels=frame["pixel_identity"],
                        geometry={k: detector[k]
                                  for k in ("confidence", "classes", "kind")}),
                        dependencies=[], model=identity))
            entries.append(dict(
                base, kind="yolo_geometry", source=name,
                reason="detector_params_changed",
                confidence=detector["confidence"],
                classes=list(detector["classes"]),
                model_sha256=detector["model_sha256"],
                computation_key=key, archived_profile=j0))
            continue
        j0, _d = same_geometry[0]
        frame = rows[j0]["raw"]["frames"][0]
        geometry_key = next(
            s["computation_key"] for s in rows[j0]["stages"]
            if s["stage"] == "yolo_geometry" and s.get("source") == name)
        existing = sorted({r["view"]["fingerprint"]
                           for jj, _d in same_geometry
                           for r in rows[jj]["raw"]["frames"][0]["detectors"][name]})
        # Crops are owed only where this frame actually has regions.
        for region in frame["detectors"][name]:
            view = _view_for(region["bbox"], frame["image_size"],
                             detector["wd_view"], rows[j0]["rgb_sha256"])
            entries.append(dict(
                base, kind="wd_crop", source=name,
                region_id=region["region_id"], geometry_key=geometry_key,
                crop_policy=view["fingerprint"],
                existing_fingerprints=existing))
    return entries


# --------------------------------------------------------------------------
# Public API.
# --------------------------------------------------------------------------

def verify(source, plan, entries, profiles, labels, *, prepared=None,
           memory=None, receipt):
    """Stream-verify the whole archive; return a summary or raise.

    ``source`` is a v1 path/stream or the trusted ``PodRecords`` adapter;
    ``receipt`` is the producer's published external archive receipt
    ({schema, archive, sha256, size}) and is mandatory.  The summary is
    returned only after the single verification pass completed: header,
    every row, tail, producer counters and clean EOF all checked.
    """
    spec = _Spec(plan, entries, profiles, labels, prepared)
    factory, schema, charge_records = _bind(source, plan, receipt, memory)
    stats = _consume(factory, spec, schema, charge_records, memory, None)
    return {"schema": schema, "plan_sha256": plan.sha256,
            "frames": stats["frames"], "profiles": len(profiles),
            "rows": stats["frames"] * len(profiles), "model_calls": 0}


def replay(source, plan, entries, profiles, labels, targets=None, *,
           prepared=None, memory=None, receipt):
    """Reuse_only results per frame/target, or refuse.

    ``targets`` defaults to the archived profiles.  A target whose
    inference part (WD model pins, enabled detectors, confidence/classes,
    WD views) is not present in the archive raises :class:`MissingCrops`
    carrying a ``pod-replay-missing-v1`` plan; no model is ever called
    (``model_calls`` is accounted as an explicit zero).

    Nothing is emitted before the single acceptance pass completed: the
    archive is verified once (header, rows, tail, counters, EOF, external
    receipt), the verified rows are spooled to a private temporary disk
    file, and only then are results computed from the spool.  The
    unverified source is never reopened.

    The return value is a closable iterator that owns the spool: it is
    exhausted by iteration, or released deterministically by ``close()``
    — callable even before the first ``next()``.  Cleanup failures chain
    onto the primary failure instead of masking or ignoring it.
    """
    spec = _Spec(plan, entries, profiles, labels, prepared)
    raw_targets = list(profiles) if targets is None else list(targets)
    _require(raw_targets and all(type(t) is dict for t in raw_targets),
             "targets must be a nonempty sequence of profile dicts")
    for target in raw_targets:
        _validate_profile(target)
    factory, schema, charge_records = _bind(source, plan, receipt, memory)
    spool = _Spool(memory, plan=plan, expected_size=receipt["size"])
    try:
        stats = _consume(factory, spec, schema, charge_records, memory,
                         lambda index, row: spool.put(index, row))
        weights = stats["weights"]
        resolutions = [_Resolution(spec, t, weights) for t in raw_targets]
        missing = []
        for frame_view in _spool_frames(spool, spec):
            for target_index, resolution in enumerate(resolutions):
                missing.extend(_frame_entries(frame_view, spec, resolution,
                                              target_index, weights))
        if missing:
            raise MissingCrops({"schema": MISSING_SCHEMA, "model_calls": 0,
                                "entries": missing})
    except BaseException as primary:
        # Setup failure: release the spool without masking the primary
        # error — a failing cleanup is chained, never ignored.
        cleanup = None
        try:
            spool.close()
        except BaseException as exc:
            cleanup = exc
        _chain(primary, cleanup)
    return _ReplaySeries(spool, lambda: _emit(spool, spec, resolutions,
                                              weights))


def _emit(spool, spec, resolutions, weights):
    ops = _ops()
    filter_version = _filter_version()
    for frame_view in _spool_frames(spool, spec):
        entry = frame_view["entry"]
        for target_index, resolution in enumerate(resolutions):
            merged = _merged_frame(frame_view["rows"], resolution,
                                   spec, weights)
            enabled = [d for d in resolution.target["detectors"]
                       if d["enabled"]]
            if resolution.exact_profile is None:
                configs = [
                    _target_config(detector, next(
                        s["model_path"] for s in merged["source_settings"]
                        if s["name"] == detector["name"]))
                    for detector in enabled]
                # Policy replay must bind the rules it actually
                # applies: the replayed frame carries the target
                # source settings, not the archived ones.
                merged["source_settings"] = [
                    config.to_dict() for config in configs]
            else:
                configs = None
            result = ops.apply_filters(
                ops.Bundle.pack(
                    "evidence",
                    {"model": frame_view["rows"][0]["raw"]["model"],
                     "frames": [merged]}),
                _policy_options(resolution.target), configs
            ).data()["frames"][0]
            _require(result["settings"]["sources"]
                     == result["source_settings"],
                     "replayed result does not bind its source settings")
            identity = merged["geometry"]["yolo"]
            yield {
                "index": frame_view["index"], "ref": entry.ref,
                "target": target_index,
                "profile": resolution.target["name"],
                "profile_digest": _content_hash(resolution.target),
                "caption": ops.formatted_text(result),
                "parity": _frame_signature(result),
                "result": result,
                # Real weights behind the reuse: the WD weights and
                # the archived detector identities actually used.
                "weights_sha256": dict(
                    wd=frame_view["rows"][0]["raw"]["model"]
                    ["identity"]["files"]["weights"],
                    detectors={g["name"]:
                               g["model_identity"]["files"]["weights"]
                               for g in identity}),
                "filter_version": filter_version,
                "model_calls": 0,
            }


class _ReplaySeries:
    """Owns the spool for one replay run.

    A plain generator cannot be cleaned up before its first ``next()``:
    ``gen.close()`` on an unstarted generator never runs the body's
    ``finally``, so a caller abandoning the series early — or a factory
    failure such as a stock-filter import error — used to leave the
    private spool behind.  This iterator owns the spool explicitly:
    ``close()`` is deterministic even before the first record is
    requested, every failure path (factory error, mid-iteration refusal,
    exhaustion) releases it, and a failing cleanup is chained onto the
    primary failure instead of replacing or ignoring it.
    """

    def __init__(self, spool, factory):
        self._spool = spool
        self._factory = factory
        self._iterator = None
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise ReplayError("replay series is closed")
        if self._iterator is None:
            try:
                self._iterator = self._factory()
            except BaseException as primary:
                self._discard(primary)   # always re-raises the primary
        try:
            return next(self._iterator)
        except StopIteration:
            self.close()   # cleanup errors surface: the series is complete
            raise
        except BaseException as primary:
            self._discard(primary)   # always re-raises the primary

    def close(self):
        """Deterministic cleanup, safe before the first ``next()``."""
        if self._closed:
            return
        self._closed = True
        iterator, self._iterator = self._iterator, None
        first = None
        if iterator is not None:
            try:
                iterator.close()
            except BaseException as exc:
                first = exc
        try:
            self._spool.close()
        except BaseException as exc:
            if first is None:
                first = exc
        if first is not None:
            raise first

    def _discard(self, primary):
        """Cleanup after a primary failure without masking it.

        The primary exception is carried explicitly (never re-derived
        from the interpreter's current-exception state, which inside the
        cleanup handler is the cleanup error itself): a failing cleanup
        is chained onto the primary as ``__cause__`` — it replaces
        nothing and is never silently ignored, and no cause cycle is
        left behind.
        """
        cleanup = None
        try:
            self.close()
        except BaseException as exc:
            cleanup = exc
        _chain(primary, cleanup)

    def __del__(self):
        # Best-effort finalizer for an abandoned series; errors cannot
        # propagate from __del__, the explicit close() contract reports
        # cleanup failures.
        try:
            self.close()
        except BaseException:
            pass
