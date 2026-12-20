"""Operator adapter: compact replay projection rows -> cohort score.

This is the operator-side scoring adapter for task 3.4. It consumes, one
row at a time, *compact* projection rows produced on the pod by
``wdv3_server.replay_projection`` over already-verified replay results
(``index, ref, target, profile, profile_digest, general,
parity_commitment, seq``) and feeds each row's general tags into
``manager.pod_metrics``. Full replay results never reach this laptop:
no local inference, replay/filter execution, signature recomputation
or image decoding happens here, and no model/parity stack is imported.
The upstream verified pass and the pod-side projection are the
caller's; this adapter re-verifies the bindings it relies on (row
identity, exact target binding, the projection sequence chain against
the replay terminal receipt, entry/split bijection, source plan and
primary terminal receipt, tag-dict shape) and issues nothing until the
final sequence/terminal check after the last row. This adapter does
not replace the operator archive acceptance of task 3.2.

Strict mode (``expected_replay_facts=...``) additionally binds the
verified producer replay receipt: the trusted operator's frozen facts
are compared against the declared target bindings before the stream,
and after exhaustion ``replay_terminal.expect_replay_receipt()`` is
read exactly once and compared -- with exact types -- against those
facts, the approved entries, the bindings and the projection terminal.
The verified receipt is reported as ``result["replay_receipt"]`` and
bound into ``scoring_sha256``. Strict never accepts a legacy stream
and never falls back. Strict rows must also arrive in the producer's
frame-major order: the ``(index, target)`` pair at every zero-based
position must equal ``divmod(position, total_targets)``, checked before
the row is accepted -- a permuted stream with validly recomputed
sequence, terminal and receipt still refuses.

Spool cleanup never aborts on a single close/unlink error: every spool
is attempted, no path ever leaks into a message, the primary error
classification is preserved, and a cleanup failure on an otherwise
successful run refuses impersonally as "spool cleanup failed".
Cancellation (BaseException, incl. ``asyncio.CancelledError``) cleans
the spools before propagating untouched.

Source and targets are independent axes and are never derived from one
another by position:

- *Source* (what ran on the pod): an independently verified source
  ``Plan`` plus its ``entries`` and archived/source profile dicts, in
  plan order. The plan is revalidated, its ``inputs`` must equal the
  entry commitments in order, its ``profiles_sha256`` must equal the
  digest of the source profile list, and its split/vocabulary pins must
  equal the caller's pins -- a substituted plan refuses before any row
  is consumed. The verified terminal receipt
  (``{"end": plan.sha256, "counters": [...]}``, one counter dict per
  *source* profile) is shape-checked, frozen as a copy, and reported
  under ``source.terminal``. There may be a single source profile (the
  usual primary ``E`` run) whose counters say nothing about how many
  replay targets exist.
- *Targets* (what replay produced): an ordered tuple of
  ``TargetBinding(code, profile_sha256, profile_name)``; a row's
  ``target`` index selects exactly one binding, and the row must carry
  that binding's digest *and* profile name. Permuting targets, or
  presenting a row under another target's index, refuses. Targets may
  be six archived variants or many policy-only variants derived from a
  single source profile; no target is ever inferred from a source
  profile's position or digest.
- *Reuse-only* scoring: the separate ``ReuseReceipt`` (run header) and
  every per-target header are explicit caller declarations
  (``complete``/``mode``/``model_calls``) that ``pod_metrics`` validates
  as all-zero before any row is consumed. Passing primary counters (or
  any non-zero counter) as a reuse header refuses the whole stream; an
  all-zero primary receipt likewise does not by itself declare reuse.

History values (one canonical digest of each frame's sorted general set,
in ``frame_id`` order -- exactly the ``values`` a later disclosure step
consumes) are computed from the same rows fed to the scorer, spooled to
fixed-width disk files in the caller's operator spool directory (one
65-byte line per frame per target, random-access by sorted position),
and bound to the verified run: the output carries the population
(split manifest pin), frame/group counts, the scorer report digest and
its per-target output/tag-delta commitments, the source plan/terminal
binding, the ordered targets binding, the reuse declaration, the
entry-commitment digest and each target's ``values_sha256``/spool size
under one ``scoring_sha256``. The injected ``history_spool_bytes``
measurement (the exact spool size) is declared to the scorer at
``begin_profile`` time, so disk usage is bound into the report and its
``delta_vs_a`` measurements like any other caller-measured
disk/traffic/duration delta; this adapter invents no other measurements.

The result is operator-only (``status="research_only"``,
``eligible=False``, ``audience="operator"``). There is no agent view and
this module does not touch publication history/disclosures: callers may
wrap ``history_values`` into a disclosure candidate themselves, in a
separate authorised step. Spool files remain the caller's files at the
returned paths' directory; keep that directory alive while iterating
``history_values``.
"""
import hashlib
import math
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from wdv3_server.contract import Plan, digest as contract_digest
from wdv3_server.manifest import Original, check_manifest

from .pod_metrics import CALLS, PROFILES, PodMetricsError, StreamingScorer, digest

SCHEMA = "pod-scoring-v3"
_PROJECTION_SCHEMA = "pod-replay-projection-v1"
_ROW_KEYS = {"index", "ref", "target", "profile", "profile_digest",
             "general", "parity_commitment", "seq"}
_HEADER_KEYS = {"cost_us", "complete", "mode", "model_calls"}
_TARGET_KEYS = {"code", "profile_sha256", "profile_name"}
_REUSE_KEYS = {"complete", "mode", "model_calls"}
_REPLAY_TERMINAL_KEYS = {"end", "sequence_sha256", "rows", "by_target"}
# Strict mode (expected_replay_facts): the same fact/receipt format
# wdv3_server.replay_projection's strict stream produces and consumes.
_REPLAY_FACT_KEYS = {"filter_version", "targets"}
_REPLAY_TARGET_FACT_KEYS = {"profile_sha256", "profile_name", "weights"}
_REPLAY_WEIGHTS_KEYS = {"wd", "detectors"}
_REPLAY_RECEIPT_KEYS = {"plan_sha256", "sequence_sha256", "rows",
                        "filter_version", "targets", "by_target",
                        "model_calls", "refs_sha256", "receipt_sha256"}
_REPLAY_RECEIPT_TARGET_KEYS = {"profile_sha256", "profile_name",
                               "weights_sha256"}
_ERROR = "Invalid or incomplete pod scoring stream"
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_REF = re.compile(r"[0-9a-f]{32}\Z")
_LINE = 65  # 64 hex chars + "\n"; history spool records are fixed width


class PodScoringError(ValueError):
    """Generic refusal. Messages carry no refs, frame keys or tag names."""

    def __init__(self, message=_ERROR):
        super().__init__(message)


def _require(ok):
    if not ok:
        raise PodScoringError()


def _pin(value):
    return type(value) is str and _PIN.fullmatch(value) is not None


def _valid_tag(tag):
    return (type(tag) is str and bool(tag) and tag.isprintable()
            and not any(c.isspace() for c in tag))


@dataclass(frozen=True)
class TargetBinding:
    """One ordered replay target: cohort code, profile pin, row name.

    ``profile_name`` is the exact ``profile`` string replay rows for this
    target carry (the target profile dict's ``name`` upstream -- often
    ``"pilot"`` for every variant, never assumed equal to ``code``).
    """

    code: str
    profile_sha256: str
    profile_name: str

    def __post_init__(self):
        _require(type(self.code) is str and self.code in PROFILES
                 and _pin(self.profile_sha256)
                 and type(self.profile_name) is str and bool(self.profile_name))


@dataclass(frozen=True)
class ReuseReceipt:
    """Run-level reuse-only declaration, separate from primary counters.

    ``model_calls`` is a caller mapping; the scorer validates that every
    value is an exact integer zero. This object is never populated from
    the source terminal counters by this adapter.
    """

    complete: object
    mode: object
    model_calls: object


def _coerce_target(raw):
    if isinstance(raw, TargetBinding):
        return raw
    _require(isinstance(raw, Mapping) and set(raw) == _TARGET_KEYS)
    return TargetBinding(code=raw["code"], profile_sha256=raw["profile_sha256"],
                         profile_name=raw["profile_name"])


def _coerce_reuse(raw):
    if isinstance(raw, ReuseReceipt):
        return raw
    _require(isinstance(raw, Mapping) and set(raw) == _REUSE_KEYS)
    return ReuseReceipt(complete=raw["complete"], mode=raw["mode"],
                        model_calls=raw["model_calls"])


def _replay_terminal_copy(terminal, plan_sha256):
    """Freeze/shape-check the projection terminal receipt (counts later).

    The terminal binds the plan and the *actual* projection sequence:
    ``sequence_sha256`` must equal the adapter-recomputed chain head
    after the last row, before anything is issued.
    """
    _require(_pin(plan_sha256) and isinstance(terminal, Mapping)
             and set(terminal) == _REPLAY_TERMINAL_KEYS
             and terminal["end"] == plan_sha256
             and _pin(terminal["sequence_sha256"])
             and type(terminal["rows"]) is int and terminal["rows"] >= 0
             and isinstance(terminal["by_target"], Mapping))
    by_target = {}
    for key, count in terminal["by_target"].items():
        _require(type(key) is str and key.isdigit()
                 and type(count) is int and count >= 0)
        by_target[key] = count
    return dict(end=plan_sha256, sequence_sha256=terminal["sequence_sha256"],
                rows=terminal["rows"], by_target=by_target)


def _replay_facts_copy(expected_replay_facts):
    """Freeze the independently expected strict replay facts before any row.

    Same shape the strict pod projector validates: the pinned filter
    version plus, per target index, the pinned profile digest/name and
    the expected WD/detector weight pins. The trusted operator supplies
    these from outside the stream; they are never derived from the rows
    being checked and are never re-read after freezing.
    """
    _require(isinstance(expected_replay_facts, Mapping)
             and set(expected_replay_facts) == _REPLAY_FACT_KEYS
             and _pin(expected_replay_facts["filter_version"]))
    targets = expected_replay_facts["targets"]
    _require(not isinstance(targets, (str, bytes, bytearray, Mapping))
             and isinstance(targets, Iterable))
    frozen = []
    for item in targets:
        _require(isinstance(item, Mapping)
                 and set(item) == _REPLAY_TARGET_FACT_KEYS
                 and _pin(item["profile_sha256"])
                 and type(item["profile_name"]) is str
                 and bool(item["profile_name"]))
        weights = item["weights"]
        _require(isinstance(weights, Mapping)
                 and set(weights) == _REPLAY_WEIGHTS_KEYS
                 and _pin(weights["wd"])
                 and isinstance(weights["detectors"], Mapping))
        detectors = {}
        for name, det_pin in weights["detectors"].items():
            _require(type(name) is str and bool(name) and _pin(det_pin))
            detectors[name] = det_pin
        frozen.append(dict(profile_sha256=item["profile_sha256"],
                           profile_name=item["profile_name"],
                           weights=dict(wd=weights["wd"], detectors=detectors)))
    _require(bool(frozen))
    return dict(filter_version=expected_replay_facts["filter_version"],
                targets=tuple(frozen))


def _replay_receipt_copy(raw, plan_sha256, entries, facts, replay_term,
                         bindings):
    """Validate and freeze the verified producer replay receipt (strict).

    The receipt comes from ``replay_terminal.expect_replay_receipt()``
    read exactly once after the stream is exhausted. Every field is
    compared with exact types against independent expectations -- the
    frozen operator facts, the approved entries and declared target
    bindings, and the projection terminal -- and then re-signed locally
    before it is reported, so a stale receipt_sha256 cannot ride along.
    """
    _require(isinstance(raw, Mapping) and set(raw) == _REPLAY_RECEIPT_KEYS)
    _require(type(raw["plan_sha256"]) is str
             and raw["plan_sha256"] == plan_sha256)
    _require(_pin(raw["sequence_sha256"])
             and raw["sequence_sha256"] == replay_term["sequence_sha256"])
    _require(type(raw["rows"]) is int and raw["rows"] == replay_term["rows"])
    _require(type(raw["filter_version"]) is str
             and raw["filter_version"] == facts["filter_version"])
    targets = raw["targets"]
    _require(type(targets) in (list, tuple)
             and len(targets) == len(facts["targets"]))
    frozen_targets = []
    for item, fact, binding in zip(targets, facts["targets"], bindings,
                                   strict=True):
        _require(isinstance(item, Mapping)
                 and set(item) == _REPLAY_RECEIPT_TARGET_KEYS)
        _require(type(item["profile_sha256"]) is str
                 and item["profile_sha256"] == fact["profile_sha256"]
                 == binding.profile_sha256)
        _require(type(item["profile_name"]) is str
                 and item["profile_name"] == fact["profile_name"]
                 == binding.profile_name)
        weights = item["weights_sha256"]
        expected = fact["weights"]
        _require(isinstance(weights, Mapping)
                 and set(weights) == _REPLAY_WEIGHTS_KEYS
                 and type(weights["wd"]) is str
                 and weights["wd"] == expected["wd"])
        detectors = weights["detectors"]
        _require(isinstance(detectors, Mapping)
                 and detectors == expected["detectors"])
        frozen_targets.append(dict(
            profile_sha256=item["profile_sha256"],
            profile_name=item["profile_name"],
            weights_sha256=dict(wd=weights["wd"],
                                detectors=dict(detectors))))
    by_target = raw["by_target"]
    _require(type(by_target) is dict
             and all(type(key) is str and key.isdigit()
                     and type(count) is int and count >= 0
                     for key, count in by_target.items())
             and by_target == replay_term["by_target"])
    _require(type(raw["model_calls"]) is int and raw["model_calls"] == 0)
    refs_sha256 = digest([entry.ref for entry in entries])
    _require(type(raw["refs_sha256"]) is str
             and raw["refs_sha256"] == refs_sha256)
    frozen = dict(plan_sha256=plan_sha256,
                  sequence_sha256=replay_term["sequence_sha256"],
                  rows=replay_term["rows"],
                  filter_version=facts["filter_version"],
                  targets=tuple(frozen_targets),
                  by_target=dict(replay_term["by_target"]),
                  model_calls=0,
                  refs_sha256=refs_sha256)
    _require(type(raw["receipt_sha256"]) is str
             and raw["receipt_sha256"] == digest(frozen))
    frozen["receipt_sha256"] = raw["receipt_sha256"]
    return frozen


def _resolve_deferred_terminal(source):
    """Read a deferred replay terminal exactly once, after exhaustion.

    Accepted deferred readers (never touched before the row loop ends):
    a sink list populated by ``project_stream(..., terminal_sink=sink)``
    (exactly one terminal), an object with ``expect_terminal()`` /
    ``terminal`` (``ProjectedStream``), or a zero-argument callable
    returning the terminal mapping. A pre-pinned mapping never reaches
    here -- it was copied and validated up front, and is not re-read.
    """
    if isinstance(source, list):
        _require(len(source) == 1)
        return source[0]
    expect = getattr(source, "expect_terminal", None)
    if callable(expect):
        return expect()
    missing = object()
    terminal = getattr(source, "terminal", missing)
    if terminal is not missing:
        return terminal
    if callable(source):
        return source()
    raise PodScoringError()


@dataclass(frozen=True, repr=False)
class HistoryValues:
    """Disk-spooled per-frame history values for one target.

    Iteration is all-or-nothing verified: the spool is re-read through
    one open handle, its exact size, record count, per-line shape and
    SHA-256 are rechecked against the values bound at scoring time, and
    only then are lines yielded from the verified in-memory snapshot.
    A spool substituted or truncated before or during re-reading raises
    ``PodScoringError`` before the first value, so no unverified prefix
    can reach a consumer (and from there a publication journal). The
    spool path itself is never repr'd or reported.
    """

    path: object
    count: int
    sha256: str
    spool_bytes: int

    def __len__(self):
        return self.count

    def _verified_bytes(self):
        _require(type(self.count) is int and self.count >= 0
                 and type(self.spool_bytes) is int
                 and self.spool_bytes == self.count * _LINE
                 and _pin(self.sha256))
        path = Path(self.path)
        _require(not path.is_symlink() and path.is_file())
        data = bytearray()
        with path.open("rb") as stream:
            _require(os.fstat(stream.fileno()).st_size == self.spool_bytes)
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                data.extend(chunk)
                _require(len(data) <= self.spool_bytes)
        _require(len(data) == self.spool_bytes
                 and hashlib.sha256(bytes(data)).hexdigest() == self.sha256)
        for pos in range(self.count):
            line = data[pos * _LINE:(pos + 1) * _LINE]
            _require(line[_LINE - 1:_LINE] == b"\n"
                     and _pin(bytes(line[:_LINE - 1]).decode("ascii")))
        return bytes(data)

    def __iter__(self):
        data = self._verified_bytes()
        return iter(data[pos * _LINE:pos * _LINE + _LINE - 1].decode("ascii")
                    for pos in range(self.count))

    def __repr__(self):
        return (f"HistoryValues(count={self.count!r}, sha256={self.sha256!r}, "
                f"spool_bytes={self.spool_bytes!r})")


def _general_names(general):
    """Validate a compact ``general`` score dict; return its tag names.

    Compact rows carry only ``merged_tags.general`` from the pod-side
    projection: a *dict* of tag -> score, not a list. Keys must be valid
    tag names and every value an exact ``int``/``float`` probability in
    ``[0, 1]`` (booleans, strings, NaN, infinities and out-of-range
    numbers refuse).
    """
    _require(type(general) is dict)
    for tag, score in general.items():
        _require(_valid_tag(tag) and type(score) in (int, float)
                 and math.isfinite(score) and 0 <= score <= 1)
    return list(general)


def _terminal_copy(terminal, plan_sha256, source_profile_count):
    """Freeze and shape-check a verified terminal (tail) receipt copy.

    The counters belong to the *source* (archived) profiles, in source
    order; their count is independent of the number of replay targets.
    """
    _require(_pin(plan_sha256) and isinstance(terminal, Mapping)
             and set(terminal) == {"end", "counters"}
             and terminal["end"] == plan_sha256)
    counters = terminal["counters"]
    _require(type(counters) in (list, tuple)
             and len(counters) == source_profile_count)
    copied = []
    for counter in counters:
        _require(type(counter) is dict and set(counter) == CALLS
                 and all(type(n) is int and n >= 0 for n in counter.values()))
        copied.append(dict(counter))
    return copied


def _source_digests(plan, entries, source_profiles, vocabulary_sha256,
                    manifest_sha256):
    """Verify the independent source Plan/entries/profiles binding.

    Returns the source profile digests in source order. Nothing here
    derives a target binding: source digests are reported as source
    facts only, even when a target happens to carry the same digest.
    """
    _require(type(plan) is Plan)
    rebuilt = Plan(**asdict(plan))
    _require(rebuilt == plan and plan.role == "search"
             and plan.partition == "search"
             and plan.split_sha256 == manifest_sha256
             and plan.vocabulary_sha256 == vocabulary_sha256)
    _require(type(entries) is tuple and entries
             and all(type(e) is Original for e in entries)
             and all(type(e.size) is int and e.size > 0 for e in entries))
    _require(type(source_profiles) is tuple and source_profiles
             and all(type(p) is dict for p in source_profiles))
    digests = [contract_digest(p) for p in source_profiles]
    _require(plan.profiles_sha256 == contract_digest(list(source_profiles))
             and plan.inputs == tuple(entry.commitment for entry in entries))
    check_manifest(plan, entries)
    return digests


class _Spools:
    """Created spool files, for cleanup on any failure (no partials)."""

    def __init__(self):
        self.records = []  # [Path, handle-or-None, code]
        # Impersonal marker: some close/unlink attempt failed. No paths
        # are ever recorded or reported from cleanup failures.
        self.cleanup_failed = False

    def create(self, path, code):
        """Exclusive creation (``x+b``): a file that appears between the
        check and the open -- or is hidden from it by a race -- must never
        be truncated; a foreign path is not registered on refusal."""
        _require(not path.is_symlink())
        try:
            handle = path.open("x+b")
        except FileExistsError:
            raise PodScoringError() from None
        self.records.append([path, handle, code])
        return handle

    def close_all(self):
        # One failed close never stops the other spools; the flag stays
        # cumulative so the caller still sees it after discard.
        for _path, handle, _code in self.records:
            if handle is None:
                continue
            try:
                handle.close()
            except OSError:
                self.cleanup_failed = True

    def discard(self):
        failed = False
        for path, handle, _code in self.records:
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    failed = True
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # One stuck file never blocks removing the others, and
                # its path never leaks into an error message.
                failed = True
        self.records.clear()
        # Cumulative across close_all and every discard: any cleanup
        # failure of this run stays visible to the caller, never visible
        # for a single attempt only.
        self.cleanup_failed = self.cleanup_failed or failed
        return self.cleanup_failed


def score_replay_stream(rows, *, manifest, manifest_sha256, vocabulary_sha256,
                        search_snapshot_sha256, group_assignments_sha256,
                        split_frames, source_plan, source_entries,
                        source_profiles, targets, references,
                        general_vocabulary, terminal, replay_terminal,
                        reuse_receipt, profile_headers, spool_dir,
                        control_groups=None, expected_replay_facts=None):
    """Score one compact projection row stream; return the operator report.

    ``rows`` is consumed exactly once, in the projection's actual
    sequence order (the ``seq`` chain; reordering refuses).
    ``replay_terminal`` is the projection terminal receipt
    ``{end, sequence_sha256, rows, by_target}`` for that sequence: either
    a pre-pinned mapping (already verified file; copied/validated up
    front, never re-read) or a deferred reader -- a ``project_stream``
    sink list, a ``ProjectedStream``, or a zero-arg callable -- read
    exactly once after ``rows`` is exhausted and fully validated
    (pins, counts, sequence) before any result exists.
    ``source_plan``/``source_entries``/``source_profiles`` are the
    independently verified primary run (see module docstring);
    ``terminal`` counts source profiles only. ``targets`` is the ordered
    tuple of ``TargetBinding`` (or exact-key mappings) for this replay
    pass, in replay ``target`` order; its length is independent of the
    source profile count. ``reuse_receipt`` is the run-level reuse-only
    declaration, separate from ``terminal``. ``profile_headers`` maps
    each target code to its explicit reuse-only header plus ``cost_us``
    (and optional ``measurements``, e.g. caller-measured disk deltas;
    ``history_spool_bytes`` is owned here).

    Strict mode: passing ``expected_replay_facts`` (the trusted
    operator's frozen replay facts, same shape the strict pod
    projector validates) requires the deferred reader to also expose
    ``expect_replay_receipt()``. The receipt is read exactly once after
    exhaustion, before any result exists, compared against those facts,
    the approved entries, the declared bindings and the projection
    terminal with exact types, and reported as ``result["replay_receipt"]``
    (also bound into ``scoring_sha256``). Strict never accepts a legacy
    stream: no pre-pinned mapping, sink list, plain callable or
    8-key legacy projection can satisfy it, and any failure is a total
    refusal, never a fallback.
    """
    spools = _Spools()
    try:
        return _score(rows, spools, manifest=manifest,
                      manifest_sha256=manifest_sha256,
                      vocabulary_sha256=vocabulary_sha256,
                      search_snapshot_sha256=search_snapshot_sha256,
                      group_assignments_sha256=group_assignments_sha256,
                      split_frames=split_frames, source_plan=source_plan,
                      source_entries=source_entries,
                      source_profiles=source_profiles, targets=targets,
                      references=references,
                      general_vocabulary=general_vocabulary, terminal=terminal,
                      replay_terminal=replay_terminal,
                      reuse_receipt=reuse_receipt,
                      profile_headers=profile_headers, spool_dir=spool_dir,
                      control_groups=control_groups,
                      expected_replay_facts=expected_replay_facts)
    except PodScoringError as error:
        # Tolerant cleanup never replaces the primary classification; a
        # cleanup failure is only noted on the raised error (no paths),
        # like pod_scoring_history does.
        if spools.discard():
            error.spool_cleanup_failed = True
        raise
    except Exception:
        error = PodScoringError()
        if spools.discard():
            error.spool_cleanup_failed = True
        raise error from None
    except BaseException as error:
        # Cancellation (asyncio.CancelledError, KeyboardInterrupt): clean
        # every spool impersonally -- no paths -- then propagate the
        # original cancellation untouched, noting a cleanup failure on it
        # without ever changing its type or message.
        if spools.discard():
            error.spool_cleanup_failed = True
        raise


def _score(rows, spools, *, manifest, manifest_sha256, vocabulary_sha256,
           search_snapshot_sha256, group_assignments_sha256, split_frames,
           source_plan, source_entries, source_profiles, targets, references,
           general_vocabulary, terminal, replay_terminal, reuse_receipt,
           profile_headers, spool_dir, control_groups,
           expected_replay_facts=None):
    # Strict facts are frozen before anything else: never from the rows,
    # never re-read, and invalid facts refuse before the stream starts.
    strict = expected_replay_facts is not None
    replay_facts = None if not strict else _replay_facts_copy(
        expected_replay_facts)
    entries = source_entries
    source_digests = _source_digests(source_plan, entries, source_profiles,
                                     vocabulary_sha256, manifest_sha256)
    primary_counters = _terminal_copy(terminal, source_plan.sha256,
                                      len(source_digests))
    if isinstance(replay_terminal, Mapping):
        _require(not strict)  # strict needs the producer replay receipt
        replay_term = _replay_terminal_copy(replay_terminal,
                                            source_plan.sha256)
        replay_deferred = None
    else:
        _require(isinstance(replay_terminal, list) or callable(replay_terminal)
                 or callable(getattr(replay_terminal, "expect_terminal", None))
                 or hasattr(type(replay_terminal), "terminal"))
        _require(not strict or callable(
            getattr(replay_terminal, "expect_replay_receipt", None)))
        replay_term = None
        replay_deferred = replay_terminal
    reuse = _coerce_reuse(reuse_receipt)
    _require(isinstance(reuse.model_calls, Mapping))
    reuse_model_calls = dict(reuse.model_calls)

    _require(not isinstance(targets, (str, bytes, Mapping))
             and isinstance(targets, Iterable))
    bindings = tuple(_coerce_target(raw) for raw in targets)
    codes = [binding.code for binding in bindings]
    _require(bindings and len(set(codes)) == len(codes) and "A" in codes
             and len({b.profile_sha256 for b in bindings}) == len(bindings))
    profiles = {binding.code: binding.profile_sha256 for binding in bindings}
    if strict:
        # The frozen operator facts must bind every declared target,
        # positionally, before a single row is consumed.
        _require(len(replay_facts["targets"]) == len(bindings))
        for fact, binding in zip(replay_facts["targets"], bindings,
                                 strict=True):
            _require(fact["profile_sha256"] == binding.profile_sha256
                     and fact["profile_name"] == binding.profile_name)

    _require(not isinstance(split_frames, (str, bytes, bytearray, Mapping))
             and isinstance(split_frames, Iterable))
    split_rows = list(split_frames)
    _require(isinstance(spool_dir, (str, os.PathLike)))
    spool_root = Path(spool_dir)
    _require(spool_root.is_dir() and not spool_root.is_symlink())
    _require(not isinstance(rows, (str, bytes, bytearray, Mapping))
             and isinstance(rows, Iterable))

    scorer = StreamingScorer(
        manifest=manifest, manifest_sha256=manifest_sha256,
        vocabulary_sha256=vocabulary_sha256, profiles=profiles,
        split_frames=split_rows,
        search_snapshot_sha256=search_snapshot_sha256,
        group_assignments_sha256=group_assignments_sha256,
        references=references,
        general_vocabulary=general_vocabulary, run_complete=reuse.complete,
        run_mode=reuse.mode, run_model_calls=reuse_model_calls,
        control_groups=control_groups)

    expected = scorer.expected_frames()
    _require(len(entries) == len(expected))
    seen_refs = set()
    for entry in entries:
        frame = scorer.expected_for_ref(entry.ref)
        _require(frame.image_sha256 == entry.image_sha256
                 and entry.ref not in seen_refs)
        seen_refs.add(entry.ref)
    positions = {frame.key: pos for pos, frame in enumerate(expected)}
    spool_bytes = len(expected) * _LINE
    if replay_deferred is None:
        _require(replay_term["rows"] == len(expected) * len(bindings)
                 and replay_term["by_target"] == {
                     str(pos): len(expected) for pos in range(len(bindings))})

    handles = {}
    memory_spools = {}
    for binding in bindings:
        handle = spools.create(
            spool_root / f"{binding.code}-{binding.profile_sha256}.values",
            binding.code)
        handle.truncate(spool_bytes)
        handle.seek(0)
        handles[binding.code] = handle
        # In-memory mirror of every written line: the expected spool
        # digest is computed from these real rows at write time,
        # independently of any later file read (no TOCTOU window).
        memory_spools[binding.code] = bytearray(spool_bytes)

    _require(isinstance(profile_headers, Mapping)
             and set(profile_headers) == set(codes))
    reuse_profiles = {}
    for binding in bindings:
        code = binding.code
        header = profile_headers[code]
        _require(isinstance(header, Mapping)
                 and _HEADER_KEYS <= set(header) <= _HEADER_KEYS | {"measurements"})
        raw_measurements = header.get("measurements")
        if raw_measurements is None:
            raw_measurements = {}
        _require(isinstance(raw_measurements, Mapping)
                 and "history_spool_bytes" not in raw_measurements)
        measurements = dict(raw_measurements)
        measurements["history_spool_bytes"] = spool_bytes
        scorer.begin_profile(
            code, profile_sha256=binding.profile_sha256,
            cost_us=header["cost_us"], complete=header["complete"],
            mode=header["mode"], model_calls=header["model_calls"],
            measurements=measurements)
        reuse_profiles[code] = dict(complete=header["complete"],
                                    mode=header["mode"],
                                    model_calls=dict(header["model_calls"]))

    seen = set()
    parity_records = {binding.code: [] for binding in bindings}
    seq_prev = digest([_PROJECTION_SCHEMA, source_plan.sha256])
    total = 0
    maximum = len(expected) * len(bindings)
    for row in rows:
        total += 1
        _require(total <= maximum and isinstance(row, Mapping)
                 and set(row) == _ROW_KEYS)
        index, ref, target = row["index"], row["ref"], row["target"]
        _require(type(index) is int and 0 <= index < len(entries)
                 and entries[index].ref == ref
                 and type(ref) is str and _REF.fullmatch(ref) is not None)
        _require(type(target) is int and 0 <= target < len(bindings))
        if strict:
            # Strict pins the producer's frame-major emission independently
            # of the chain: the pair at this zero-based position must be
            # exactly divmod(position, total_targets), even when the seq
            # chain, terminal and receipt were all validly recomputed for
            # a permuted order. Checked before the row is accepted.
            _require(divmod(total - 1, len(bindings)) == (index, target))
        binding = bindings[target]
        code = binding.code
        _require(row["profile_digest"] == binding.profile_sha256
                 and row["profile"] == binding.profile_name
                 and _pin(row["parity_commitment"]))
        general = row["general"]
        tags = _general_names(general)
        seq_record = [index, ref, target, row["profile"],
                      row["profile_digest"],
                      [[tag, general[tag]] for tag in sorted(general)],
                      row["parity_commitment"]]
        _require(row["seq"] == digest([seq_prev, seq_record]))
        seq_prev = row["seq"]
        key = (target, index)
        _require(key not in seen)
        seen.add(key)
        scorer.add_frame(code, scorer.frame_id_for_ref(ref),
                         image_sha256=entries[index].image_sha256,
                         general_tags=tags)
        value = digest(sorted(tags))
        line = (value + "\n").encode("ascii")
        offset = positions[scorer.frame_id_for_ref(ref)] * _LINE
        handle = handles[code]
        handle.seek(offset)
        _require(handle.write(line) == _LINE)
        memory_spools[code][offset:offset + _LINE] = line
        parity_records[code].append(row["parity_commitment"])
    # Deferred terminal: read exactly once, only now that rows are
    # exhausted, then validate pins/counts/sequence before issuing.
    if replay_deferred is not None:
        replay_term = _replay_terminal_copy(
            _resolve_deferred_terminal(replay_deferred), source_plan.sha256)
        _require(replay_term["rows"] == len(expected) * len(bindings)
                 and replay_term["by_target"] == {
                     str(pos): len(expected) for pos in range(len(bindings))})
    # Final sequence check: nothing is issued before this point.
    _require(seq_prev == replay_term["sequence_sha256"]
             and total == replay_term["rows"])
    replay_receipt = None
    if strict:
        # Exactly one read of the verified producer replay receipt, after
        # the rows are exhausted and before any result is computed; it is
        # compared against the frozen operator facts, the approved
        # entries, the declared bindings and the projection terminal.
        replay_receipt = _replay_receipt_copy(
            replay_deferred.expect_replay_receipt(), source_plan.sha256,
            entries, replay_facts, replay_term, bindings)
    for binding in bindings:
        scorer.end_profile(binding.code)
    report = scorer.finalize()

    spools.close_all()
    history_profiles, history_values = {}, {}
    for path, _handle, code in spools.records:
        # Expected digest from the in-memory mirror written row by row;
        # the file must agree with it exactly at close.
        values_sha = hashlib.sha256(bytes(memory_spools[code])).hexdigest()
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
        size = path.stat().st_size
        _require(size == spool_bytes and hasher.hexdigest() == values_sha)
        parity_seed = digest(["pod-parity-commitment-v1", code,
                              profiles[code], source_plan.sha256,
                              manifest_sha256])
        history_profiles[code] = dict(
            profile_sha256=profiles[code], values_sha256=values_sha,
            spool_bytes=size, frames=len(expected),
            parity_commitment=dict(
                count=len(parity_records[code]),
                sha256=hashlib.sha256(
                    parity_seed.encode("ascii")
                    + "".join(sorted(parity_records[code])).encode("ascii")
                ).hexdigest()),
            output_commitment=dict(report["profiles"][code]["output_commitment"]),
            tag_delta_commitment=dict(
                report["profiles"][code]["tag_delta_commitment"]))
        history_values[code] = HistoryValues(path=path, count=len(expected),
                                             sha256=values_sha,
                                             spool_bytes=size)
    if spools.cleanup_failed:
        # A close/unlink error left the spool state not cleanly closed;
        # refuse impersonally (no paths) after every spool was still
        # attempted and the content checks above were completed. The
        # handler discards the spools and preserves this classification.
        raise PodScoringError("spool cleanup failed")

    target_rows = [dict(index=pos, code=binding.code,
                        profile_sha256=binding.profile_sha256,
                        profile_name=binding.profile_name)
                   for pos, binding in enumerate(bindings)]
    core = dict(
        schema=SCHEMA, status="research_only", eligible=False,
        audience="operator", report=report,
        source=dict(
            plan_sha256=source_plan.sha256,
            plan=dict(role=source_plan.role, partition=source_plan.partition,
                      split_sha256=source_plan.split_sha256,
                      profiles_sha256=source_plan.profiles_sha256,
                      limits_sha256=source_plan.limits_sha256,
                      versions_sha256=source_plan.versions_sha256,
                      vocabulary_sha256=source_plan.vocabulary_sha256,
                      ends=list(source_plan.ends),
                      inputs_sha256=digest(list(source_plan.inputs))),
            entries_sha256=digest([entry.commitment for entry in entries]),
            source_profile_count=len(source_digests),
            source_profile_digests=list(source_digests),
            terminal=dict(counters=primary_counters,
                          counters_sha256=digest(
                              dict(end=source_plan.sha256,
                                   counters=primary_counters)))),
        targets=dict(bindings=target_rows,
                     targets_sha256=digest(target_rows)),
        replay=dict(plan_sha256=source_plan.sha256,
                    sequence_sha256=replay_term["sequence_sha256"],
                    rows=replay_term["rows"],
                    by_target=dict(replay_term["by_target"])),
        **({"replay_receipt": replay_receipt} if strict else {}),
        reuse=dict(complete=reuse.complete, mode=reuse.mode,
                   model_calls=reuse_model_calls, profiles=reuse_profiles),
        history=dict(population=manifest_sha256, frames=len(expected),
                     groups=report["groups"],
                     result_sha256=report["result_sha256"],
                     profiles=history_profiles))
    core["scoring_sha256"] = digest(core)
    result = dict(core)
    result["history_values"] = history_values
    return result


__all__ = [
    "SCHEMA", "HistoryValues", "PodScoringError", "ReuseReceipt",
    "TargetBinding", "score_replay_stream",
]
