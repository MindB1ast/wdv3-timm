"""Private operator handoff for a strict compact replay, never an agent result.

Use fresh, operator-owned directories for the publication and the independent
pin. Reserve both paths permanently for one attempt. Keep the returned digest
with trusted run inputs; before save it is also written independently to
<pin_path>.sha256 in the external operator store. Never derive it from a
recovered anchor. On PublicationUnknown use recover, never repeat publication.
The operator store and private directories must not be rolled back together.
Reopen while search is still authorized, before pinning the evaluation final.
"""
import json
import os
import tempfile
import time
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from audit.pod_score_evidence import (EvidenceError, OperatorPins, admit_registry_open,
                                      read_evidence, save_evidence)
from manager import pod_api
from manager.pod_disclosure_registry import PodDisclosureRegistry
from manager.pod_metrics import CALLS, _canonical, digest
from manager.pod_scoring import ReuseReceipt, _general_names
from manager.pod_scoring_catalog import reverify_projection
from manager.pod_scoring_history import score_and_disclose


class PublicationUnknown(EvidenceError):
    """No verified completion. This is never permission to disclose again."""

    def __init__(self):
        ValueError.__init__(self, "Publication outcome unknown; do not republish")


def _check(ok):
    if not ok:
        raise EvidenceError()


def measure_replay(bundle, timeout=180):
    """Measure one shared local replay, including spawn and shutdown, not inference."""
    import psutil
    from audit import pod_campaign_e2e as server

    start = time.perf_counter_ns()
    deadline = time.monotonic() + timeout
    samples = peak = 0
    with server.child(server.replay, bundle) as (pipe, receive, process):
        worker = psutil.Process(process.pid)
        while True:
            try:
                peak = max(peak, worker.memory_info().rss)
                samples += 1
            except psutil.NoSuchProcess:
                break
            if pipe.poll(.02):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("synthetic replay")
        replay = receive(max(0, deadline - time.monotonic()))
    elapsed = (time.perf_counter_ns() - start) // 1000
    _check(samples and peak and elapsed)
    return replay, dict(
        scope="shared synthetic replay; wall includes process start and exit",
        replay_us=elapsed, peak_rss_bytes=peak, rss_samples=samples,
        rss_scope="replay PID only, sampled until reply, nominal interval 20 ms",
        import_scope="compact JSONL payload bytes including line endings, counted once; not network",
        profile_cost_scope="sum of JSON decode wall time in microseconds per target, excluding file reads",
        vram_bytes=None, cost_microrub=None, cost_microusd=None)


def _sync_dir(path):
    # Unlike best-effort cleanup, a failed durability barrier must stop publication.
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _create(path, value):
    """Publish a complete file exclusively, with no overwrite on restart."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "record"
        with stage.open("xb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(stage, path)
        _sync_dir(path.parent)


def _load(path):
    _check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 << 20)
    raw = path.read_bytes()
    value = json.loads(raw)
    _check(raw == _canonical(value))
    return value


def _line(stream):
    raw = stream.readline((2 << 20) + 1)
    _check(0 < len(raw) <= 2 << 20 and raw.endswith(b"\n"))
    return raw


def _pinned_rows(stream, expected):
    actual = sha256()
    while stream.peek(1):
        raw = _line(stream)
        actual.update(raw)
        yield json.loads(raw)
    _check(actual.hexdigest() == expected)


def _measure_import(stream, projection):
    """Independent expected A-relative deltas, retaining one frame at a time."""
    codes = [target.code for target in projection.approved_targets]
    sizes = dict.fromkeys(codes, 0)
    times = dict.fromkeys(codes, 0)
    expected = sha256()
    compact = sha256()
    for index, entry in enumerate(projection.source_entries):
        predictions = {}
        for target, code in enumerate(codes):
            raw = _line(stream)
            compact.update(raw)
            start = time.perf_counter_ns()
            row = json.loads(raw)
            times[code] += time.perf_counter_ns() - start
            sizes[code] += len(raw)
            _check((row["index"], row["target"], row["ref"]) == (index, target, entry.ref))
            predictions[code] = set(_general_names(row["general"]))
        base = predictions.pop("A")
        deltas = {code: dict(added=sorted(tags - base), removed=sorted(base - tags))
                  for code, tags in predictions.items()}
        expected.update(_canonical(dict(ref=entry.ref, A=sorted(base), deltas=deltas)) + b"\n")
    _check(not stream.read(1))
    headers = {
        code: dict(cost_us=times[code] // 1000, complete=True, mode="reuse_only",
                   model_calls=dict.fromkeys(CALLS, 0), measurements=dict(traffic_bytes=sizes[code]))
        for code in codes}
    return headers, expected.hexdigest(), compact.hexdigest()


def _external(pin_path, suffix):
    return pin_path.with_name(pin_path.name + suffix)


def _ready(directory, anchor_digest):
    _sync_dir(directory / "evidence")
    _create(directory / "ready.json", {"anchor_sha256": anchor_digest})


def _reserve(directory, pin_path, projection):
    _check(not pin_path.resolve().is_relative_to(directory.resolve()))
    for path in (pin_path, _external(pin_path, ".sha256")):
        _check(not path.exists() and not path.is_symlink())
    directory.mkdir(mode=0o700)
    _sync_dir(directory.parent)
    (directory / "evidence").mkdir(mode=0o700)
    attempt = dict(schema="operator-attempt-v1", projection_sha256=projection.projection_sha256,
                   attempt_id=os.urandom(16).hex())
    # Exclusive reservations: neither a new output directory nor a new
    # pin path alone can bypass an interrupted attempt.
    _create(directory / "attempt.json", attempt)
    _create(_external(pin_path, ".attempt"), attempt)
    return attempt


def publish(directory, pin_path, *, compact, reader_factory, projection, shared,
            references, general_vocabulary, journal_root, registry, **scoring):
    """Publish once. reader_factory wraps an iterator with its verified replay receipts."""
    try:
        attempt = _reserve(directory, pin_path, projection)
        context = dict(projection=projection, references=references,
                       general_vocabulary=general_vocabulary, journal_root=journal_root, registry=registry)
        return _publish(directory, pin_path, compact, reader_factory, shared, context, scoring, attempt)
    except Exception:
        raise PublicationUnknown() from None


def _publish(directory, pin_path, compact, reader_factory, shared, context, scoring, attempt):
    with compact.open("rb") as stream:
        headers, delta_pin, compact_pin = _measure_import(stream, context["projection"])
        _create(directory / "headers.json", headers)
        _create(directory / "shared.json", shared)
        stream.seek(0)
        summary = score_and_disclose(reader_factory(_pinned_rows(stream, compact_pin)), profile_headers=headers,
                                     reuse_receipt=ReuseReceipt(True, "reuse_only", dict.fromkeys(CALLS, 0)),
                                     **context, **scoring)
        _create(directory / "summary.json", summary)
        receipt = summary["registry_receipt"]
        # Pin the original publication, not whatever heads happen to exist
        # later. save/read_evidence verify both stores against those pins.
        pins = OperatorPins(digest(summary), summary["head_after"], receipt["seq"], receipt["head_sha256"])
        anchor = dict(schema="operator-campaign-pin-v2", pins=asdict(pins),
                      attempt_sha256=digest(attempt), headers_sha256=digest(headers),
                      compact_sha256=compact_pin, shared_sha256=digest(shared), deltas_sha256=delta_pin)
        expected = digest(anchor)
        _create(pin_path, anchor)
        _create(_external(pin_path, ".sha256"), expected)
        stream.seek(0)
        save_evidence(directory / "evidence" / "scores.jsonl", _pinned_rows(stream, compact_pin),
                      profile_headers=headers, summary=summary, pins=pins, **context)
    _ready(directory, expected)
    return summary, expected


def reopen(directory, pin_path, expected_anchor, *, catalog, journal_root, projection,
           campaign, keys, expected_node_sha256, references, general_vocabulary,
           current_pins=None):
    """Reauthorize and verify without compact rows, spools or a new disclosure.

    After append, supply independently tracked OperatorPins with the original
    summary digest and both current heads. Never derive them from storage
    under review. Omission requires the original heads to still be current.
    """
    return _restore(directory, pin_path, expected_anchor, compact=None, catalog=catalog,
                    journal_root=journal_root, projection=projection, campaign=campaign, keys=keys,
                    expected_node_sha256=expected_node_sha256, references=references,
                    general_vocabulary=general_vocabulary, current_pins=current_pins)


def recover(directory, pin_path, expected_anchor, *, compact, current_pins=None, **context):
    """Complete only the local sidecar. Same trusted inputs and result as reopen.

    Use the separately retained digest, never hash pin_path to obtain it.
    Missing pins or summary require operator reconciliation outside this API.
    """
    return _restore(directory, pin_path, expected_anchor, compact=compact,
                    current_pins=current_pins, **context)


def _restore(directory, pin_path, expected_anchor, **context):
    try:
        return _verified(directory, pin_path, expected_anchor, **context)
    except Exception:
        raise PublicationUnknown() from None


def _verified(directory, pin_path, expected_anchor, *, compact, current_pins, catalog, journal_root, projection,
              campaign, keys, expected_node_sha256, references, general_vocabulary):
    _check(not directory.is_symlink() and not (directory / "evidence").is_symlink()
           and not pin_path.resolve().is_relative_to(directory.resolve()))
    _check(_load(_external(pin_path, ".sha256")) == expected_anchor)
    anchor = _load(pin_path)
    _check(digest(anchor) == expected_anchor and anchor["schema"] == "operator-campaign-pin-v2")
    attempt = _load(directory / "attempt.json")
    _check(attempt == _load(_external(pin_path, ".attempt"))
           and attempt["projection_sha256"] == projection.projection_sha256
           and digest(attempt) == anchor["attempt_sha256"])
    ready = directory / "ready.json"
    complete = ready.exists()
    if complete:
        _check(_load(ready) == {"anchor_sha256": expected_anchor})
    else:
        _check(compact is not None and not ready.is_symlink())
    original = OperatorPins(**anchor["pins"])
    summary = _load(directory / "summary.json")
    shared = _load(directory / "shared.json")
    # Bind the anchor to the exact two ancestors that score evidence _history
    # locates by hash in the fully verified chains before linking or yielding.
    _check(digest(summary) == original.summary_sha256 and digest(shared) == anchor["shared_sha256"]
           and summary["head_after"] == original.journal_head
           and summary["registry_receipt"] == {"seq": original.registry_seq,
                                               "head_sha256": original.registry_head})
    pins = original if current_pins is None else current_pins
    _check(type(pins) is OperatorPins and pins.summary_sha256 == original.summary_sha256)
    # Registry construction takes its own write transaction. Finish it before
    # serializing reauthorization and the entire read against pin/reveal.
    registry = PodDisclosureRegistry(catalog, before_verify=admit_registry_open)
    access = pod_api.access_from_storage(catalog)
    with pod_api.search_access(access, projection.grant_name, surface="queue", write=True) as (db, scope, run):
        _check(run == projection.run_id)
        projection = reverify_projection(projection, db, scope, campaign, keys,
                                         expected_node_sha256=expected_node_sha256)
        context = dict(projection=projection, summary=summary, pins=pins, references=references,
                       general_vocabulary=general_vocabulary, journal_root=journal_root, registry=registry)
        path = directory / "evidence" / "scores.jsonl"
        if not complete and not path.exists():
            headers = _load(directory / "headers.json")
            _check(digest(headers) == anchor["headers_sha256"] and not path.is_symlink()
                   and compact.is_file() and not compact.is_symlink())
            with compact.open("rb") as stream:
                # Do not remeasure. Verify the exact bytes fed to save, including
                # whitespace and the final newline, before its atomic link.
                save_evidence(path, _pinned_rows(stream, anchor["compact_sha256"]),
                              profile_headers=headers, **context)
        # Also handles a crash after the exclusive evidence link. Never
        # replace an existing file, even if its verification fails.
        rows = read_evidence(path, **context)
        actual = sha256()
        with closing(rows):
            header = next(rows)
            for entry, row in zip(projection.source_entries, rows, strict=True):
                _check(row["ref"] == entry.ref)
                actual.update(_canonical(row) + b"\n")
        _check(actual.hexdigest() == anchor["deltas_sha256"])
        if not complete:
            _ready(directory, expected_anchor)
    return summary, shared, header["observations"]
