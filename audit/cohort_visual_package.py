"""Operator-only handoff around OptimizerEvaluator.pin_final; no dispatch or claim.

The caller supplies an authorized evaluation AccessContext and SourcePins from
independently verified operator records, never from the bundle or agent input.
prepare_package(..., record_prepared=append) calls append(Prepared) under the
catalog writer lock. Return True only after durable append to a separate private
journal. Do not reenter Manager there. The caller then pins the attempt through
Manager. For issue_report, reload Prepared AND SourcePins from trusted storage.
There is deliberately no "trust this package" entry point.
"""
from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from manager import optimizer_data as data, optimizer_store as store
from manager.optimizer_contract import (
    apply_changes, canonical, digest, plan_digest, profile_digest, validate_candidate,
)
from manager.pod_evaluation import _check_final

from . import cohort_search_replay as replay, cohort_visual_report as report


MAX_BYTES = 64 << 20


@dataclass(frozen=True, slots=True)
class SourcePins:
    """Trusted search projections bound together by the operator's source journal.

    All projection hashes use optimizer_contract.digest. previews_sha256 covers
    {frame: {part,image_sha256,pixel_sha256,preview_sha256}} from authenticated
    preview receipts. evidence_sha256 covers {frame: {tag: [decision,...]}} from
    verified trace + geometry, in original order. measurements_sha256 covers the
    ordered benchmark rows. None means no such projection; only {} / [] allowed.
    journal_sha256 is the independent commitment to authenticated provenance
    (preview receipts, and trace/measurement logs when supplied), not a digest
    of this bundle. The operator adapter must verify those logs before use.
    a_sha256 is the approved normalized replay A, NOT the Manager plan base.
    Both digests must match completed attempts in this run without rewriting
    names, paths, metadata or detectors. For final A use the same attempt twice.
    control_groups comes from the operator's sealed group aggregate.
    """
    split: str
    run_id: str
    a_attempt: str
    a_sha256: str
    attempt: str
    final_sha256: str
    control_groups: int
    journal_sha256: str
    plan_sha256: str
    versions_sha256: str
    split_sha256: str
    search_sha256: str
    manifest_sha256: str
    run_sha256: str
    previews_sha256: str
    evidence_sha256: str | None
    measurements_sha256: str | None
    final: str
    synthetic: bool


@dataclass(frozen=True, slots=True)
class Prepared:
    """Independent journal entry, not proof of Manager fixation."""
    split: str
    run_id: str
    a_attempt: str
    a_sha256: str
    attempt: str
    sources_sha256: str
    final_sha256: str
    receipt_sha256: str
    package_sha256: str


def _require(ok):
    if not ok:
        raise ValueError("Invalid visual handoff")


def _approved_replay(sources, base, configs):
    """Only operator-selected config files; no catalog or image loader from base."""
    _require(base["split"] == sources.split and base["snapshot_sha256"] == sources.search_sha256)
    profiles = replay.profiles(base, configs)
    _require(profile_digest(profiles["A"]) == sources.a_sha256)
    if sources.final in profiles:
        _require(profile_digest(profiles[sources.final]) == sources.final_sha256)


def _completed(db, run, regional, attempt, expected):
    row = db.execute(
        """SELECT a.changes,a.run,a.repeat_key,l.reused,r.profile_digest,r.versions,
                  r.snapshot_digest,r.components
           FROM optimizer_run_attempts l JOIN optimizer_attempts a ON a.id=l.attempt
           JOIN optimizer_repeats r ON r.attempt=a.id AND r.run=a.run AND r.repeat_key=a.repeat_key
           JOIN optimizer_run_splits b ON b.run=a.run
           WHERE l.run=? AND a.id=? AND b.split=? AND a.status='completed' AND r.state='completed'""",
        (run["id"], attempt, run["split"])).fetchone()
    snapshot, versions = run["snapshot_digest"], run["versions"]
    _require(row and row["reused"] == int(row["run"] != run["id"])
             and row["snapshot_digest"] == snapshot and row["versions"] == canonical(versions))
    changes = validate_candidate(json.loads(row["changes"]), run["bounds"], regional)
    profile = profile_digest(apply_changes(regional, changes))
    _require(profile == row["profile_digest"] == expected
             and row["repeat_key"] == store._run_repeat_key(profile, snapshot, versions, run["split"])
             and row["components"] == canonical(dict(profile=profile, snapshot=snapshot, **versions)))
    return profile


def _selection(db, access, sources, *, pinned):
    _require(type(sources) is SourcePins and type(access) is data.AccessContext
             and access.split_id == sources.split and access.run_id == sources.run_id
             and type(sources.synthetic) is bool
             and re.fullmatch("[0-9a-f]{64}", sources.journal_sha256))
    split = data._require_access(access, ("evaluation",))
    if not pinned:
        data.assert_search_open(db, split)
        _require(not db.execute("SELECT 1 FROM optimizer_split_reveals WHERE split=?", (split,)).fetchone())
    run = data._bound_run(db, access, ("evaluation",))
    record = data._split(db, split)
    sealed = json.loads(record["body"])
    # Count assignments in the authenticated split manifest, never closed frame rows.
    groups = sealed["groups"]
    _require(digest(sealed) == record["manifest_digest"]
             and len(dict(groups)) == len(groups)
             and type(sources.control_groups) is int
             and sources.control_groups == sum(part == "closed" for _, part in groups))
    _require(run["plan_digest"] == sources.plan_sha256
             and digest(run["versions"]) == sources.versions_sha256
             and run["snapshot_digest"] == sources.search_sha256)
    search = store.snapshot(db, run["snapshot_digest"])["snapshot"]
    baseline = store.profile(db, run["profile_id"])
    regional = baseline["profile"]
    _require(digest(search) == sources.search_sha256 and profile_digest(regional) == baseline["digest"]
             and regional["tagger"]["labels_sha256"] == search["vocabulary_sha256"]
             and plan_digest(dict(schema_version=1, profile=regional, snapshot=search,
                                  hypothesis=run["hypothesis"], bounds=run["bounds"],
                                  budget=run["budget"], metric=run["metric"])) == sources.plan_sha256)
    _require((sources.final == "A") == (sources.a_attempt == sources.attempt)
             and (sources.final == "A") == (sources.a_sha256 == sources.final_sha256))
    bound = dict(run, split=split)
    approved_a = _completed(db, bound, regional, sources.a_attempt, sources.a_sha256)
    candidate = (approved_a if sources.final == "A" else
                 _completed(db, bound, regional, sources.attempt, sources.final_sha256))
    if pinned:
        row = db.execute("SELECT * FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                         (split, sources.run_id)).fetchone()
        _require(row and row["attempt"] == sources.attempt)
        _check_final(db, record, run, row, search["vocabulary_sha256"])
        _require(profile_digest(json.loads(row["body"])["profiles"]["candidate"]) == candidate)
    else:
        _require(not db.execute(
            """SELECT 1 FROM optimizer_run_attempts l JOIN optimizer_attempts a ON l.attempt=a.id
               JOIN optimizer_run_splits b ON b.run=l.run WHERE b.split=?
               AND a.status IN ('reserved','running','unknown') LIMIT 1""", (split,)).fetchone())
    return approved_a, candidate


def _projection(value, expected, empty):
    _require(type(value) is type(empty))
    if expected is None:
        _require(value == empty)
    else:
        _require(digest(value) == expected)


def _receipt(sources, candidate, records, evidence, measurements):
    _require(type(records) is dict and digest(records) == sources.previews_sha256)
    _projection(evidence, sources.evidence_sha256, {})
    _projection(measurements, sources.measurements_sha256, [])
    _require(evidence.keys() <= records.keys())
    for tags in evidence.values():
        for decisions in tags.values():
            for decision in decisions:
                _require(set(decision) <= {"source", "bbox", "reason", "trace", "a", "final"})
                if "trace" in decision:
                    _require(set(decision["trace"]) <= {"profile_sha256", "rule", "owner",
                                                        "effect", "score", "decision_index"})
    for row in measurements:
        _require(set(row) == {"profile", "size", "mode", "result"})
    proofs = {}
    for key, record in records.items():
        _require(set(record) == {"part", "image_sha256", "pixel_sha256", "preview_sha256"}
                 and record["preview_sha256"] != record["image_sha256"])
        proofs[key] = dict(record, evidence=evidence[key]) if key in evidence else record
    return dict(schema="cohort-visual-v1", part="search", synthetic=sources.synthetic,
                split_sha256=sources.split_sha256, search_sha256=sources.search_sha256,
                manifest_sha256=sources.manifest_sha256, run_sha256=sources.run_sha256,
                final=sources.final, final_sha256=candidate, previews=proofs, measurements=measurements)


def _check_inputs(inputs, sources, baseline, candidate):
    receipt = inputs["receipt"]
    proofs = receipt["previews"]
    records = {k: {field: value for field, value in proof.items() if field != "evidence"}
               for k, proof in proofs.items()}
    evidence = {k: proof["evidence"] for k, proof in proofs.items() if "evidence" in proof}
    expected = _receipt(sources, candidate, records, evidence, receipt["measurements"])
    manifest, run = inputs["manifest"], inputs["run"]
    _require(digest(expected) == digest(receipt)
             and type(manifest["control_groups"]) is int
             and manifest["control_groups"] == sources.control_groups
             and manifest["profiles"]["A"] == baseline
             and manifest["profiles"][sources.final] == candidate
             and inputs["previews"].keys() == proofs.keys())
    # Keep only scorer projections, not arbitrary metadata, captions or other categories.
    _require(set(manifest) <= {"schema", "part", "frames", "profiles", "vocabulary_sha256",
                               "search_sha256", "control_groups"}
             and set(run) == {"part", "manifest_sha256", "mode", "complete", "model_calls", "results"})
    for frame in manifest["frames"].values():
        _require(set(frame) <= {"part", "group", "size", "image_sha256", "label_sha256"})
    for label in inputs["labels"].values():
        _require(set(label) == {"general"})
    for result in run["results"].values():
        _require(set(result) <= {"part", "profile_sha256", "mode", "complete",
                                 "model_calls", "cost_us", "frames"})
        for cell in result["frames"].values():
            _require(set(cell["merged_tags"]) == {"general"})


def _validate_before_pin(db, split, inputs, receipt_pin):
    """Reuse the renderer's checks without writing a provisional HTML file."""
    receipt, run = inputs["receipt"], inputs["run"]
    frames, summary = report._verify(db, split, receipt, receipt_pin, inputs["manifest"],
                                     inputs["labels"], inputs["vocabulary"], run)
    proofs, final = receipt["previews"], receipt["final"]
    size = len((report.HEAD + report._overview(summary, final, receipt["synthetic"], len(proofs))
                + report._benchmarks(receipt["measurements"], list(frames), final)
                + "</body></html>").encode())
    for index, (key, frame) in enumerate(frames.items(), 1):
        if key in proofs:
            card = report._card(index, key, frame, proofs[key], inputs["previews"][key],
                                run, final, inputs["labels"])
            size += len(card.encode())
            _require(size <= 16 << 20)


def _pack(inputs, sources_pin):
    vocabulary, previews = inputs["vocabulary"], inputs["previews"]
    _require(type(vocabulary) is bytes and len(vocabulary) <= 32 << 20
             and type(previews) is dict and 0 < len(previews) <= 100
             and all(type(raw) is bytes and len(raw) <= 256 << 10 for raw in previews.values()))
    body = dict(inputs, schema="cohort-visual-package-v1", sources_sha256=sources_pin,
                vocabulary=b64encode(vocabulary).decode("ascii"),
                previews={k: b64encode(v).decode("ascii") for k, v in previews.items()})
    raw = canonical(body).encode()
    _require(len(raw) <= MAX_BYTES)
    return raw


def _unpack(raw, sources_pin):
    bundle = json.loads(raw.decode("utf-8"))
    _require(bundle.pop("schema") == "cohort-visual-package-v1"
             and bundle.pop("sources_sha256") == sources_pin
             and set(bundle) == {"receipt", "manifest", "labels", "vocabulary", "run", "previews"})
    bundle["vocabulary"] = b64decode(bundle["vocabulary"], validate=True)
    bundle["previews"] = {k: b64decode(v, validate=True) for k, v in bundle["previews"].items()}
    return bundle


def _path(directory, pin):
    _require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin))
    root = Path(directory).resolve(strict=True)
    _require(root.is_dir())
    return root / (pin + ".cohort")


def _read(directory, pin):
    path = _path(directory, pin)
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= MAX_BYTES
             and not (info.st_mode & 0o222)
             and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    with path.open("rb") as stream:
        _require(os.path.samestat(info, os.fstat(stream.fileno())))
        raw = stream.read(MAX_BYTES + 1)
    _require(len(raw) == info.st_size and sha256(raw).hexdigest() == pin)
    return raw


def _publish(directory, pin, raw):
    """Same-directory atomic create, never replace. Reject unsupported filesystems."""
    path = _path(directory, pin)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            # Windows rename refuses an existing destination, including a symlink.
            temp.chmod(stat.S_IRUSR)
            try:
                os.rename(temp, path)
            except OSError:
                temp.chmod(stat.S_IRUSR | stat.S_IWUSR)
                raise
        else:
            temp.chmod(stat.S_IRUSR)
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    _read(directory, pin)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def prepare_package(directory, *, catalog, access, sources, replay_base, replay_configs,
                    manifest, labels, vocabulary, run,
                    preview_records, previews, evidence, measurements, record_prepared):
    """Create one immutable package before pin_final. Supply {} / [] for absent sources.

    replay_base and replay_configs are the trusted inputs to cohort_search_replay.profiles.
    Only their approved profile digests are retained. No config reread after pin.
    record_prepared is an independent append-only journal sink, not a Manager call.
    Failure after publication may leave an unregistered blob; never issue from it.
    """
    try:
        with catalog.open(True) as db:
            db.execute("PRAGMA query_only=ON")
            baseline, candidate = _selection(db, access, sources, pinned=False)
            _approved_replay(sources, replay_base, replay_configs)
            receipt = _receipt(sources, candidate, preview_records, evidence, measurements)
            source_pin = digest(asdict(sources))
            raw = _pack(dict(receipt=receipt, manifest=manifest, labels=labels,
                             vocabulary=vocabulary, run=run, previews=previews), source_pin)
            # Validate the frozen bytes, not the caller's mutable dictionaries.
            inputs = _unpack(raw, source_pin)
            _check_inputs(inputs, sources, baseline, candidate)
            receipt_pin = digest(inputs["receipt"])
            _validate_before_pin(db, sources.split, inputs, receipt_pin)
            entry = Prepared(split=sources.split, run_id=sources.run_id, a_attempt=sources.a_attempt,
                             a_sha256=baseline, attempt=sources.attempt, sources_sha256=source_pin,
                             final_sha256=candidate, receipt_sha256=receipt_pin,
                             package_sha256=sha256(raw).hexdigest())
            data.assert_search_open(db, sources.split)
            _publish(directory, entry.package_sha256, raw)
            _require(record_prepared(entry) is True)
            return entry
    except Exception:
        raise ValueError("Подготовка пакета search не подтверждена") from None


def issue_report(directory, output_directory, *, catalog, access, sources, prepared):
    """Render only the operator-journaled package matching an actual Manager final."""
    try:
        _require(type(prepared) is Prepared and type(sources) is SourcePins
                 and prepared.sources_sha256 == digest(asdict(sources))
                 and (prepared.split, prepared.run_id, prepared.attempt)
                 == (sources.split, sources.run_id, sources.attempt))
        with catalog.open(True) as db:
            db.execute("PRAGMA query_only=ON")
            baseline, candidate = _selection(db, access, sources, pinned=True)
            _require(candidate == prepared.final_sha256 and baseline == prepared.a_sha256
                     and sources.a_attempt == prepared.a_attempt)
            raw = _read(directory, prepared.package_sha256)
            inputs = _unpack(raw, prepared.sources_sha256)
            _check_inputs(inputs, sources, baseline, candidate)
            return report.save_report(output_directory, db=db, split=sources.split,
                                      receipt_sha256=prepared.receipt_sha256, **inputs)
    except Exception:
        raise ValueError("Выдача отчёта search не подтверждена") from None
