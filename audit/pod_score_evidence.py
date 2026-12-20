"""Private operator sidecar for score_and_disclose, never an agent view.

Keep the original successful summary and its digest outside this directory.
OperatorPins combines that immutable digest with independently tracked *current*
journal/registry heads (an old publication must still be in both chains).
Supply the original profile_headers and a second pass over compact replay rows
to save. No publication is retried here. The directory must be operator-only.

The scorer's missing tags would disclose labels, sometimes the entire label.
Store predictions as A plus exact per-frame set differences from A instead.
Both passes recompute the real reference-relative commitments in memory with
the operator's separately held references. Neither labels nor the split nor
the metrics report are serialized. Measurements are operator observations,
not independent proof of device use or billing; cost_us is not currency.
"""
import json
import os
import sqlite3
import tempfile
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path

from Scripts.low_ram_monitor import LowRamMonitor
from manager.pod_disclosure_registry import PodDisclosureRegistry, composition_pin, _root_sha256
from manager.pod_disclosures import (MIN_GROUPS, PodDisclosureJournal, _COHORT,
                                     _cohort_lines, _supported, _sync_dir)
from manager.pod_metrics import CALLS, PROFILES, StreamingScorer, _canonical, _pin, digest
from manager.pod_scoring import _PROJECTION_SCHEMA, _ROW_KEYS, _general_names
from manager.pod_scoring_catalog import TrustedScoringProjection, projection_digest
from manager.pod_scoring_history import SCHEMA as HISTORY
from wdv3_server.contract import digest as contract_digest
from wdv3_server.manifest import MIB, RESERVE


_LINE = 2 << 20
_TOTAL = 512 << 20
_FRAMES = 4096
_MAX_WORK = 512 * MIB
_TAGS = 16384
_MEASURES = (
    "duration_us", "first_caption_us", "warmup_us", "replay_us",
    "ram_bytes", "vram_bytes", "peak_ram_bytes", "peak_vram_bytes",
    "manager_ram_bytes", "server_ram_bytes", "traffic_bytes",
    "upload_bytes", "download_bytes", "disk_bytes_delta", "cost_microrub",
    "cost_microusd", "history_spool_bytes",
)


class EvidenceError(ValueError):
    def __init__(self):
        super().__init__("Operator score evidence unavailable")


def _check(ok):
    if not ok:
        raise EvidenceError()


def _projection_work(*roots):
    """Bound deepcopy/asdict, JSON text, UTF-8 and parser temporaries.

    Walk without encoding, copying or building a visited set. Count repeated
    objects repeatedly, as JSON does; depth and work caps also reject cycles.
    """
    work = 0

    def visit(value, depth):
        nonlocal work
        _check(depth <= 32)
        work += 384  # container entries, object headers, encoder fragments
        if type(value) is str:
            _check(len(value) <= 65536)
            work += len(value) * (16 if value.isascii() else 48)
        elif type(value) is int:
            _check(value.bit_length() <= 128)
        _check(work <= 160 * MIB)
        if type(value) is dict:
            for key, child in value.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif type(value) in (tuple, list):
            for child in value:
                visit(child, depth + 1)
        elif is_dataclass(value):
            for field in fields(value):
                visit(getattr(value, field.name), depth + 1)
        else:
            _check(value is None or type(value) in (str, bool, int, float))

    for root in roots:
        visit(root, 0)
    return work


def _working_bytes(p, summary, vocabulary):
    """Conservative extra working set, not just serialized evidence size."""
    _check(isinstance(p, TrustedScoringProjection) and type(vocabulary) is bytes
           and 0 < len(vocabulary) <= 4 * MIB)
    n, targets, split = len(p.source_entries), len(p.approved_targets), len(p.split_frames)
    _check(0 < n <= _FRAMES and n <= split <= 8192
           and 0 < targets <= len(PROFILES) and targets == len(p.approved_profiles)
           and len(p.expected_refs) == n and len(p.source_plan.inputs) == n)
    # CPython bytes(32) object, list slot/overallocation and allocator
    # rounding, twice per cell. Include both sorted pointer vectors, join
    # buffers and seed concatenation even though commitments seal in turn.
    cells = n * targets
    scoring = cells * (2 * 112 + 65 + 1) + n * 2 * (24 + 32 + 32)
    # Split projection, ExpectedFrames, maps/sets, sorted positions and
    # cohort lines. Journal reread can include *all* profiles, not only
    # this calculation's targets: pair sets and every tuple prefix.
    indexes = split * 12288 + n * 8192
    width = len(PROFILES)
    history = n * (128 * (width * (width - 1) // 2) + width * (768 + 8 * width))
    # CSV decoding, names and sets. Bound row count independently of bytes.
    rows = vocabulary.count(b"\n") + vocabulary.count(b"\r") + 1
    _check(rows <= 131072)
    csv = len(vocabulary) * 16 + rows * 512
    # Concurrent bounded JSON lines, decoded strings, tag sets, canonical
    # copies, scorer scratch, SQLite and fixed profile state.
    scratch = 48 * _LINE + targets * 65536
    total = scratch + csv + scoring + indexes + history + _projection_work(p, summary)
    _check(total <= _MAX_WORK)
    return total


def _admit(work):
    _check(work <= _MAX_WORK)
    available = LowRamMonitor().preflight()["available_bytes"]
    _check(type(available) is int and available >= RESERVE + work)


def _head(db, pins):
    _check(db.execute("SELECT 1 FROM pod_disclosure_registry_head "
                      "WHERE id=1 AND seq=? AND head_sha256=?",
                      (pins.registry_seq, pins.registry_head)).fetchone() is not None)


def _registry_bytes(db, pins):
    _check(type(pins) is OperatorPins and db.in_transaction)
    _head(db, pins)
    return _registry_work(db, pins.registry_seq)


def _registry_work(db, seq):
    """Scalar aggregates only, over the whole trusted Catalog, in one snapshot."""
    # _verified_inner retains ALL decoded JSON cores while _verify_derived
    # builds both the chain-derived and actual sets/maps. Bound malformed
    # SQLite cells too, before converting any entry body to Python text.
    count, bodies, size, largest = db.execute(
        "SELECT count(*),count(body),coalesce(sum(length(CAST(body AS BLOB))),0),"
        "coalesce(max(length(CAST(body AS BLOB))),0) "
        "FROM pod_disclosure_registry_entries").fetchone()
    _check(count == bodies == seq and (not count or 0 < largest <= 65536))
    work = 4 * MIB + count * 8192 + size * 48 + largest * 32
    # Fixed SQL identifiers only. Count actual rows even for a corrupted
    # derived table with more rows than the pinned chain would imply.
    for table, columns in (
            ("identities", "identity_id frames groups created_seq"),
            ("aliases", "split population root_sha256 identity_id"),
            ("bindings", "identity_id cohort_sha256 local_head local_seq adopted"),
            ("reservations", "reservation_id identity_id status cohort_sha256 local_before "
             "local_after seq_before seq_after split population root_sha256 created_seq resolved_seq"),
            ("membership", "image_sha256 identity_id created_seq"),
            ("entries", "seq entry_head")):
        lengths = "+".join(f"coalesce(length(CAST({col} AS BLOB)),0)"
                           for col in columns.split())
        rows, total, maximum = db.execute(
            f"SELECT count(*),coalesce(sum({lengths}),0),coalesce(max({lengths}),0) "
            f"FROM pod_disclosure_registry_{table}").fetchone()
        _check(maximum <= 65536)
        # Membership: owned image strings/list slots and created-sequence
        # sets; per-identity container overhead is covered by identities.
        work += total * 4 + rows * (512 if table == "membership" else 3072)
    # _membership_digest sorts and JSON-encodes one identity at a time.
    # Stream groups in the existing identity index, no global temp sort.
    peak = db.execute(
        "SELECT coalesce(max(n),0) FROM (SELECT count(*) AS n FROM "
        "pod_disclosure_registry_membership INDEXED BY "
        "pod_disclosure_registry_membership_identity GROUP BY identity_id)").fetchone()[0]
    return work + peak * 512


def _limit_registry(db):
    limit = sqlite3.SQLITE_LIMIT_LENGTH
    db.setlimit(limit, min(MIB, db.getlimit(limit)))


def admit_registry_open(db):
    """Budget current replay, not publication validity. Pins are checked separately."""
    _check(db.in_transaction)
    _limit_registry(db)
    row = db.execute("SELECT seq,length(CAST(head_sha256 AS BLOB)) "
                     "FROM pod_disclosure_registry_head WHERE id=1").fetchone()
    # A missing head can only initialize an empty registry; _ensure checks
    # every table. Existing genesis still goes through full verification.
    if row is not None:
        _check(type(row[0]) is int and row[0] >= 0 and row[1] == 64)
    _admit(_registry_work(db, 0 if row is None else row[0]))


def _registry_admission(db, pins, work):
    _limit_registry(db)
    db.execute("BEGIN")
    _admit(work + _registry_bytes(db, pins))


def _preflight(projection, summary, vocabulary, registry, pins):
    _check(isinstance(registry, PodDisclosureRegistry))
    work = _working_bytes(projection, summary, vocabulary)
    _admit(work)
    with registry._catalog.open() as db:
        _registry_admission(db, pins, work)
    return work


def _bounded_tags(tags):
    chars = 0
    for i, tag in enumerate(tags):
        _check(i < _TAGS and type(tag) is str and len(tag) <= 1024)
        chars += len(tag)
        _check(chars <= _LINE // 4)
        yield tag


def _reference(callback, key):
    raw = callback(key)
    if isinstance(raw, Mapping):
        raw = raw["general"]
    _check(not isinstance(raw, (Mapping, str, bytes, bytearray)))
    return _bounded_tags(raw)


@dataclass(frozen=True)
class OperatorPins:
    summary_sha256: str
    journal_head: str
    registry_seq: int
    registry_head: str

    def __post_init__(self):
        _check(all(map(_pin, (self.summary_sha256, self.journal_head,
                              self.registry_head)))
               and type(self.registry_seq) is int and self.registry_seq > 0)


def _history(p, summary, pins, cohort, journal_root, registry, work, values):
    """Verify current storage and locate the pinned publication, even after append."""
    _check(isinstance(registry, PodDisclosureRegistry))
    scope = dict(split=p.split_id, population=p.manifest_sha256)
    journal = PodDisclosureJournal.open(journal_root, **scope)
    identity = composition_pin(cohort)
    current = dict(seq=pins.registry_seq, head_sha256=pins.registry_head)
    state = journal.head_state()
    _check(state["local_head"] == pins.journal_head
           and state["cohort_sha256"] == _cohort_lines(cohort)[1])
    receipt = summary["registry_receipt"]
    _check(set(receipt) == {"seq", "head_sha256"}
           and type(receipt["seq"]) is int and 0 < receipt["seq"] <= pins.registry_seq)
    # identity_for/status each open a fresh, unbudgeted global verification.
    # Instead bind admission, verification, alias, binding and prefix to
    # the very same SQLite snapshot, even if a writer appends during replay.
    with registry._catalog.open() as db:
        _registry_admission(db, pins, work)
        _check(registry._verified(db) == current)
        _check(registry._alias_identity(db, p.split_id, p.manifest_sha256,
                                        _root_sha256(journal_root)) == identity)
        registry._require_membership_verified(db, identity)
        binding = db.execute(
            "SELECT cohort_sha256,local_head,local_seq FROM pod_disclosure_registry_bindings "
            "WHERE identity_id=?", (identity,)).fetchone()
        _check(binding and tuple(binding) == (state["cohort_sha256"], pins.journal_head,
                                              state["local_seq"]))
        _check(db.execute("SELECT 1 FROM pod_disclosure_registry_reservations "
                          "WHERE identity_id=? AND status='pending' LIMIT 1",
                          (identity,)).fetchone() is None)
        row = db.execute("SELECT entry_head FROM pod_disclosure_registry_entries "
                         "WHERE seq=?", (receipt["seq"],)).fetchone()
        _check(row and row[0] == receipt["head_sha256"])
    with closing(journal._connect()) as db:
        db.execute("BEGIN")
        journal._load(db, expected_head=pins.journal_head)
        released = {}
        for (text,) in db.execute("SELECT record FROM records ORDER BY seq"):
            record = json.loads(text)
            released.update(record.get("released", {}))
            if record["head"] == summary["head_after"]:
                break
        else:
            raise EvidenceError()
    allowed = summary["allowed"]
    _check(summary["suppressed"] is (not allowed))
    if allowed:
        _check(record["previous"] == summary["head_before"]
               and type(summary["batch_index"]) is int
               and record["batch"] == summary["batch_index"]
               and sorted(record["released"]) == allowed)
    else:
        _check(summary["head_before"] == summary["head_after"]
               and summary["batch_index"] is None)
    profiles = summary["calculation_receipt"]["profiles"]
    _check(set(allowed) <= profiles.keys()
           and sorted((profiles.keys() & released.keys()) - set(allowed))
           == summary["previously_released"])
    for code in profiles.keys() & released.keys():
        _check(released[code]["profile"] == profiles[code]["profile_sha256"]
               and released[code]["values_sha256"] == profiles[code]["values_sha256"])
    # Replay the support decision for *new* withheld codes. Previously
    # released codes were already checked above. A later release must not
    # influence the pattern set at this calculation's original position.
    if summary["groups"] >= MIN_GROUPS:
        for code in profiles.keys() - released.keys():
            earlier = [journal.directory / "profiles" / entry["file"]
                       for name, entry in released.items() if name not in allowed or name < code]
            with tempfile.TemporaryDirectory(dir=journal_root) as tmp:
                candidate = Path(tmp) / "candidate.values"
                _check(candidate.write_bytes(values[code]) == len(values[code]))
                _check(not _supported(journal.directory / _COHORT, candidate,
                                      earlier, len(cohort)))
    with registry._catalog.open() as db:
        _head(db, pins)


def _measurements(headers, codes, count):
    _check(isinstance(headers, Mapping) and len(headers) == len(codes)
           and set(headers) == set(codes))
    result = {}
    for code in codes:
        h = headers[code]
        calls = h["model_calls"]
        _check(h["complete"] is True and h["mode"] == "reuse_only"
               and isinstance(calls, Mapping) and len(calls) == len(CALLS)
               and all(type(calls[k]) is int and calls[k] == 0 for k in CALLS))
        raw = h.get("measurements")
        _check(raw is None or (isinstance(raw, Mapping) and len(raw) <= len(_MEASURES)))
        measured = {} if raw is None else dict(raw)
        _check("history_spool_bytes" not in measured and measured.keys() <= set(_MEASURES))
        measured["history_spool_bytes"] = count * 65
        result[code] = dict(cost_us=h["cost_us"],
                            measurements={k: measured.get(k) for k in _MEASURES})
    return result


def _frames(rows, projection, receipt):
    stream = iter(rows)
    seq = digest([_PROJECTION_SCHEMA, projection.source_plan.sha256])
    for index, entry in enumerate(projection.source_entries):
        predictions = {}
        frame_bytes = 0
        for target, binding in enumerate(projection.approved_targets):
            row = next(stream)
            _check(isinstance(row, Mapping) and len(row) == len(_ROW_KEYS)
                   and set(row) == _ROW_KEYS and type(row["index"]) is int
                   and type(row["target"]) is int and row["index"] == index
                   and row["target"] == target and row["ref"] == entry.ref
                   and row["profile"] == binding.profile_name
                   and row["profile_digest"] == binding.profile_sha256
                   and _pin(row["parity_commitment"]))
            general = row["general"]
            _check(type(general) is dict and len(general) <= _TAGS)
            tags = set(_bounded_tags(_general_names(general)))
            frame_bytes += len(_canonical(general))
            _check(frame_bytes <= _LINE)
            seq = digest([seq, [index, entry.ref, target, binding.profile_name,
                                binding.profile_sha256, [[t, general[t]] for t in sorted(tags)],
                                row["parity_commitment"]]])
            _check(row["seq"] == seq)
            predictions[binding.code] = tags
        base = predictions.pop("A")
        # A large base removed by many targets also expands on disk.
        _check(len(_canonical(sorted(base))) * (1 + len(predictions)) <= _LINE)
        yield dict(ref=entry.ref, A=sorted(base), deltas={
            code: dict(added=sorted(tags - base), removed=sorted(base - tags))
            for code, tags in predictions.items()})
    end = object()
    _check(next(stream, end) is end and seq == receipt["replay_sequence_sha256"])


def _tags(values):
    _check(type(values) is list and len(values) <= _TAGS)
    tags = set(_bounded_tags(values))
    _check(values == sorted(tags))
    return tags


def _predictions(frame, codes):
    _check(set(frame) == {"ref", "A", "deltas"}
           and set(frame["deltas"]) == set(codes) - {"A"})
    base = _tags(frame["A"])
    yield "A", base
    for code, delta in frame["deltas"].items():
        _check(set(delta) == {"added", "removed"})
        added, removed = _tags(delta["added"]), _tags(delta["removed"])
        _check(not added & base and removed <= base)
        prediction = (base - removed) | added
        _check(len(prediction) <= _TAGS)
        yield code, prediction


def _check_line(raw, end):
    _check(0 < len(raw) <= _LINE and end <= _TOTAL
           and raw.count(b",") + raw.count(b"[") + raw.count(b"{") <= 131072)


def _line(stream):
    raw = stream.readline(_LINE + 1)
    _check_line(raw, stream.tell())
    value = json.loads(raw)
    _check(raw == _canonical(value) + b"\n")
    return value


def _write(stream, value):
    raw = _canonical(value) + b"\n"
    _check_line(raw, stream.tell() + len(raw))
    _check(stream.write(raw) == len(raw))


def _verify(stream, *, work, projection, summary, pins, references, general_vocabulary,
            journal_root, registry, source=None):
    p = projection
    _check(callable(references) and not isinstance(references, Mapping)
           and type(pins) is OperatorPins and digest(summary) == pins.summary_sha256
           and isinstance(p, TrustedScoringProjection)
           and 0 < len(p.source_entries) <= _FRAMES
           and projection_digest(p) == p.projection_sha256
           and summary["schema"] == HISTORY and summary["audience"] == "operator"
           and summary["status"] == "research_only" and summary["eligible"] is False
           and summary["spool_cleanup_failed"] is False
           and summary["split"] == p.split_id and summary["population"] == p.manifest_sha256)
    receipt = summary["calculation_receipt"]
    targets = [dict(index=i, code=t.code, profile_name=t.profile_name,
                    profile_sha256=t.profile_sha256) for i, t in enumerate(p.approved_targets)]
    codes = {t.code: t.profile_sha256 for t in p.approved_targets}
    _check(digest(receipt) == summary["calculation_receipt_sha256"]
           and receipt["projection_sha256"] == p.projection_sha256
           and receipt["source_plan_sha256"] == p.source_plan.sha256
           and receipt["source_profile_digests"] == list(map(contract_digest, p.source_profiles))
           and receipt["replay_filter_version"] == p.expected_replay_facts["filter_version"]
           and _canonical(receipt["targets"]) == _canonical(targets)
           and len(targets) == len(codes) == len(p.approved_profiles)
           and set(receipt["profiles"]) == set(codes))
    calls = dict.fromkeys(CALLS, 0)
    scorer = StreamingScorer(
        manifest=p.manifest, manifest_sha256=p.manifest_sha256, profiles=codes,
        vocabulary_sha256=p.vocabulary_sha256, split_frames=p.split_frames,
        search_snapshot_sha256=p.search_snapshot_sha256,
        group_assignments_sha256=p.group_assignments_sha256,
        references=lambda key: _reference(references, key),
        general_vocabulary=general_vocabulary,
        run_complete=True, run_mode="reuse_only", run_model_calls=calls,
        control_groups=p.control_groups)
    cohort = scorer.expected_frames()
    n = len(cohort)
    _check(type(summary["frames"]) is int and type(summary["groups"]) is int
           and n == len(p.source_entries) == summary["frames"])
    header = dict(schema="operator-score-evidence-v1", status="research_only",
                  audience="operator", eligible=False, summary_sha256=pins.summary_sha256,
                  calculation_sha256=digest(receipt), filter_version=receipt["replay_filter_version"],
                  source_profiles=list(p.source_profiles), targets=targets,
                  profiles=dict(zip(codes, p.approved_profiles, strict=True)))
    if source is None:
        stored = _line(stream)
        measures = stored.pop("observations")
        _check(_canonical(stored) == _canonical(header))
        frames = (_line(stream) for _ in range(n))
    else:
        rows, headers = source
        measures = _measurements(headers, codes, n)
        frames = _frames(rows, p, receipt)
    _check(set(measures) == set(codes))
    for code, pin in codes.items():
        item = measures[code]
        m = item["measurements"]
        _check(set(item) == {"cost_us", "measurements"} and set(m) == set(_MEASURES)
               and m["history_spool_bytes"] == n * 65)
        scorer.begin_profile(code, profile_sha256=pin, cost_us=item["cost_us"],
                             complete=True, mode="reuse_only", model_calls=calls,
                             measurements={k: v for k, v in m.items() if v is not None})
    if source is not None:
        _write(stream, dict(header, observations=measures))
    # Journal order is sorted frame_id, not replay order. Retain only
    # fixed-width digests, bounded by the cohort cap, never the tag stream.
    positions = {f.key: i for i, f in enumerate(cohort)}
    values = {code: bytearray(n * 65) for code in codes}
    for entry, frame in zip(p.source_entries, frames, strict=True):
        _check(frame["ref"] == entry.ref)
        key = scorer.frame_id_for_ref(entry.ref)
        offset = positions[key] * 65
        for code, tags in _predictions(frame, codes):
            scorer.add_frame(code, key, image_sha256=entry.image_sha256, general_tags=tags)
            values[code][offset:offset + 65] = (digest(sorted(tags)) + "\n").encode("ascii")
        if source is not None:
            _write(stream, frame)
    if source is None:
        _check(not stream.read(1))
    for t in p.approved_targets:
        scorer.end_profile(t.code)
        _check(receipt["profiles"][t.code] == dict(
            profile_name=t.profile_name, profile_sha256=t.profile_sha256,
            values_sha256=sha256(values[t.code]).hexdigest()))
    report = scorer.finalize()
    _check(report["result_sha256"] == receipt["report_sha256"]
           and digest(report["profiles"]) == receipt["report_profiles_sha256"]
           and report["groups"] == summary["groups"]
           and digest(summary) == pins.summary_sha256
           and projection_digest(p) == receipt["projection_sha256"])
    _history(p, summary, pins, cohort, journal_root, registry, work, values)


def save_evidence(path, rows, *, profile_headers, projection, summary, pins,
                  references, general_vocabulary, journal_root, registry):
    """Create once in a private existing directory. Never replace prior evidence."""
    try:
        work = _preflight(projection, summary, general_vocabulary, registry, pins)
        path = Path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "evidence"
            with stage.open("xb") as stream:
                _verify(stream, work=work, source=(rows, profile_headers), projection=projection,
                        summary=summary, pins=pins, references=references,
                        general_vocabulary=general_vocabulary,
                        journal_root=journal_root, registry=registry)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(stage, path)
            _sync_dir(path.parent)
    except Exception:
        raise EvidenceError() from None


def read_evidence(path, *, projection, summary, pins, references,
                  general_vocabulary, journal_root, registry):
    """Yield the header then search frames only after verifying a private snapshot."""
    try:
        work = _preflight(projection, summary, general_vocabulary, registry, pins)
        path = Path(path)
        _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= _TOTAL)
        with tempfile.TemporaryFile(dir=path.parent) as snapshot:
            with path.open("rb") as stream:
                while chunk := stream.read(65536):
                    _check(snapshot.tell() + len(chunk) <= _TOTAL
                           and snapshot.write(chunk) == len(chunk))
            snapshot.seek(0)
            _admit(work)
            _verify(snapshot, work=work, projection=projection, summary=summary, pins=pins,
                    references=references, general_vocabulary=general_vocabulary,
                    journal_root=journal_root, registry=registry)
            size = snapshot.tell()
            snapshot.seek(0)
            while snapshot.tell() < size:
                yield _line(snapshot)
    except Exception:
        raise EvidenceError() from None
