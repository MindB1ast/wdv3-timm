"""Unified operator path: score_with_reverification -> disclosure journal.

The only public entry point is :func:`score_and_disclose`. It calls
``pod_scoring_catalog.score_with_reverification`` itself, so no
caller-crafted result dict or ``HistoryValues`` object can enter the
history path: the result being published is the one just issued for
this stream under this projection, in this call.

Before anything is published, the issued result is independently
re-checked and a calculation receipt is fixed from it and the frozen
projection: canonical ``projection_sha256`` recomputed from the
projection's fields, ``scoring_sha256``, source plan pin and
source-profile digests recomputed from the frozen profiles, target
codes/names/pins, report profile commitments, replay sequence pins,
and every ``values_sha256`` recomputed from the verified spool lines.
Self-consistent replaced dictionaries fail these cross-checks (the
spool lines and the DB-derived projection pins do not move).

Authorization is fresh at the reserve: the journal's
``authorize_db(db)`` hook receives the registry's own Catalog
transaction (reserve, commit and the no-op head check all run it
there) and admits only an exact ``True``. The callback loads a fresh
slim access config from operator storage (no DB writes, no captured
grants, no second DB opening) and on that same connection verifies
grant, pod-only flag, split, run, queue surface, bound run and open
search against the projection binding.

Both expected heads are external and mandatory: the operator tracks
the journal head and registry receipt outside these modules and
supplies them; this adapter never substitutes the current heads read
from the storages. (The journal re-checks them under its lock, so a
stale or foreign commit refuses safely.)

The decision's ``registry_receipt`` is mandatory and strictly shaped;
its absence or breakage is treated as uncertain, never as success.
Classification follows the journal author's exceptions only:
``DisclosureUncertain`` (and any other unproven failure) is
uncertain, plain ``DisclosureError`` is a proven refusal -- head
movement alone never classifies (a foreign commit can move it too).
On uncertain outcomes this module returns nothing, claims no
rollback, and attaches ``local_head_after`` for operator recovery
through the journal author's registry reconcile path (see docs).
Temporary scoring spools are deleted after publication attempt in
every outcome; a cleanup failure never hides the original outcome
(on failure it is attached as ``spool_cleanup_failed``).

One narrow read-only seam remains, documented in docs: the canonical
cohort hash is recomputed with ``pod_disclosures._cohort_lines``.
All publication goes through the public journal/registry methods.
"""
from collections.abc import Mapping
import hashlib
from pathlib import Path

from wdv3_server.contract import digest as contract_digest

from . import optimizer_data as data
from .pod_disclosure_registry import PodDisclosureRegistry, composition_pin
from .pod_disclosures import (_cohort_lines, CandidateProfile, DisclosureError,
                              DisclosureUncertain, PodDisclosureJournal)
from .pod_metrics import digest, project_split_frames
from .pod_scoring import SCHEMA as SCORING_SCHEMA, HistoryValues
from .pod_scoring_catalog import (TrustedScoringProjection, projection_digest,
                                  score_with_reverification)

SCHEMA = "pod-scoring-history-v1"
_ERROR = "Trusted scoring history unavailable"


class PodScoringHistoryError(ValueError):
    """Generic refusal. Messages carry no values, keys or profile data."""


class PodScoringHistoryUncertainError(PodScoringHistoryError):
    """Outcome unproven: no result is issued and no rollback claimed.

    ``applied`` is True only when a local commit is confirmed (the
    journal author's ``DisclosureUncertain``, or a broken receipt on
    an allowed decision); otherwise it is None -- never guessed from
    head movement or error text. ``registry_receipt`` is always None,
    and ``reservation_id`` / ``local_head_after`` (when the author
    supplied pins) identify the unconfirmed transition for operator
    recovery via registry reconcile.
    """


def _require(ok):
    if not ok:
        raise PodScoringHistoryError(_ERROR)


def _pin(value):
    return isinstance(value, str) and len(value) == 64 \
        and all(c in "0123456789abcdef" for c in value)


def _calculation_receipt(result, projection):
    """Cross-check an internally issued result; return (candidates, cohort, receipt)."""
    _require(isinstance(projection, TrustedScoringProjection)
             and _pin(projection.projection_sha256)
             and projection_digest(projection) == projection.projection_sha256)
    _require(isinstance(result, Mapping) and not isinstance(result, str)
             and set(result) == {"schema", "status", "eligible", "audience",
                                 "report", "source", "targets", "replay",
                                 "replay_receipt", "reuse", "history",
                                 "scoring_sha256", "history_values"}
             and result["schema"] == SCORING_SCHEMA
             and result["status"] == "research_only"
             and result["eligible"] is False
             and result["audience"] == "operator"
             and _pin(result["scoring_sha256"]))
    core = {k: v for k, v in result.items()
            if k not in ("history_values", "scoring_sha256")}
    _require(digest(core) == result["scoring_sha256"])

    report, source = result["report"], result["source"]
    bindings = report["bindings"]
    _require(bindings["manifest_sha256"] == projection.manifest_sha256
             and bindings["search_snapshot_sha256"]
             == projection.search_snapshot_sha256
             and bindings["group_assignments_sha256"]
             == projection.group_assignments_sha256
             and bindings["vocabulary_sha256"] == projection.vocabulary_sha256)
    report_core = {k: v for k, v in report.items() if k != "result_sha256"}
    _require(digest(report_core) == report["result_sha256"])
    source_digests = [contract_digest(p) for p in projection.source_profiles]
    _require(source["plan_sha256"] == projection.source_plan.sha256
             and source["plan"]["split_sha256"] == projection.manifest_sha256
             and source["plan"]["profiles_sha256"]
             == projection.source_plan.profiles_sha256
             and source["plan"]["vocabulary_sha256"]
             == projection.vocabulary_sha256
             and source["source_profile_count"] == len(source_digests)
             and source["source_profile_digests"] == source_digests
             and source["entries_sha256"]
             == digest([entry.commitment
                        for entry in projection.source_entries]))

    target_rows = result["targets"]["bindings"]
    _require(isinstance(target_rows, list) and target_rows
             and digest(target_rows) == result["targets"]["targets_sha256"])
    codes = [row["code"] for row in target_rows]
    _require([r["index"] for r in target_rows] == list(range(len(codes)))
             and set(codes) == set(bindings["profiles"]))
    profiles = {row["code"]: row["profile_sha256"] for row in target_rows}
    _require(bindings["profiles"] == profiles)

    history = result["history"]
    _require(history["population"] == projection.manifest_sha256
             and history["result_sha256"] == report["result_sha256"]
             and history["frames"] == report["frames"]
             and history["groups"] == report["groups"]
             and set(history["profiles"]) == set(codes))
    replay = result["replay"]
    _require(replay["plan_sha256"] == projection.source_plan.sha256
             and replay["rows"] == history["frames"] * len(codes)
             and replay["by_target"] == {str(i): history["frames"]
                                         for i in range(len(codes))})
    # Strict replay receipt (pod_scoring issues it only under expected
    # facts; legacy/no-receipt results never publish): exact wire shape,
    # self-digest over the rest, and agreement with the approved facts,
    # the approved target bindings and this stream's replay section.
    facts = projection.expected_replay_facts
    _require(facts is not None and projection.approved_targets)
    rr = result["replay_receipt"]
    _require(isinstance(rr, Mapping)
             and set(rr) == {"plan_sha256", "sequence_sha256", "rows",
                             "filter_version", "targets", "by_target",
                             "model_calls", "refs_sha256", "receipt_sha256"}
             and _pin(rr["receipt_sha256"])
             and digest({k: v for k, v in rr.items()
                         if k != "receipt_sha256"}) == rr["receipt_sha256"]
             and rr["plan_sha256"] == projection.source_plan.sha256
             and rr["sequence_sha256"] == replay["sequence_sha256"]
             and rr["rows"] == replay["rows"]
             and rr["by_target"] == replay["by_target"]
             and type(rr["model_calls"]) is int and rr["model_calls"] == 0
             and rr["filter_version"] == facts["filter_version"]
             and rr["refs_sha256"] == digest(list(projection.expected_refs))
             and list(rr["targets"]) == [
                 dict(profile_sha256=t["profile_sha256"],
                      profile_name=t["profile_name"],
                      weights_sha256=t["weights"])
                 for t in facts["targets"]]
             and [(row["code"], row["profile_sha256"], row["profile_name"])
                  for row in target_rows]
             == [(b.code, b.profile_sha256, b.profile_name)
                 for b in projection.approved_targets])

    cohort = project_split_frames(
        projection.split_frames, manifest=projection.manifest,
        manifest_sha256=projection.manifest_sha256,
        vocabulary_sha256=projection.vocabulary_sha256,
        search_snapshot_sha256=projection.search_snapshot_sha256,
        group_assignments_sha256=projection.group_assignments_sha256)
    _require(len(cohort) == history["frames"]
             and len({frame.group for frame in cohort}) == history["groups"])

    values_by_code = result["history_values"]
    _require(isinstance(values_by_code, Mapping) and set(values_by_code) == set(codes))
    candidates, receipt_profiles = [], {}
    for row in target_rows:
        code = row["code"]
        profile = history["profiles"][code]
        values = values_by_code[code]
        _require(isinstance(values, HistoryValues)
                 and profile["profile_sha256"] == row["profile_sha256"]
                 and profile["frames"] == len(cohort)
                 and profile["output_commitment"]
                 == report["profiles"][code]["output_commitment"]
                 and profile["tag_delta_commitment"]
                 == report["profiles"][code]["tag_delta_commitment"]
                 and profile["parity_commitment"]["count"] == len(cohort)
                 and values.count == len(cohort)
                 and values.spool_bytes == len(cohort) * 65
                 and values.sha256 == profile["values_sha256"])
        lines = list(values)  # verified re-read of the scoring spool
        _require(len(lines) == len(cohort)
                 and hashlib.sha256(
                     "".join(line + "\n" for line in lines).encode("ascii")
                 ).hexdigest() == profile["values_sha256"])
        candidates.append(CandidateProfile(code, row["profile_sha256"], values))
        receipt_profiles[code] = dict(profile_sha256=row["profile_sha256"],
                                      values_sha256=profile["values_sha256"],
                                      profile_name=row["profile_name"])
    receipt = dict(
        projection_sha256=projection.projection_sha256,
        scoring_sha256=result["scoring_sha256"],
        source_plan_sha256=projection.source_plan.sha256,
        source_profile_digests=source_digests,
        targets=[dict(index=row["index"], code=row["code"],
                      profile_sha256=row["profile_sha256"],
                      profile_name=row["profile_name"]) for row in target_rows],
        report_sha256=report["result_sha256"],
        report_profiles_sha256=digest(report["profiles"]),
        replay_sequence_sha256=replay["sequence_sha256"],
        replay_receipt_sha256=rr["receipt_sha256"],
        replay_filter_version=rr["filter_version"],
        profiles=receipt_profiles)
    return candidates, cohort, receipt


def _fresh_access(catalog, grant_name, projection):
    """Fresh slim access config from storage + grant binding check (no DB writes)."""
    from . import pod_api
    _require(projection.grant_name is not None
             and grant_name == projection.grant_name)
    fresh = pod_api.access_from_storage(catalog)
    grant = fresh.grants.get(grant_name)
    _require(grant is not None and grant.get("pod_only") is True
             and grant.get("split_id") == projection.split_id)
    return fresh


def _check_on_db(db, fresh, grant_name, projection):
    """Grant/run/split/queue/open checks on an already-open Catalog tx."""
    from . import pod_api
    scope, run_id = pod_api.run_access_in_transaction(
        fresh, db, grant_name, surface="queue")
    _require(run_id == projection.run_id
             and scope.run_id == projection.run_id
             and scope.split_id == projection.split_id)
    data._bound_run(db, scope, ("queue",))
    data.assert_search_open(db, projection.split_id)


def _make_authorize_db(projection, catalog, grant_name):
    """``authorize_db(db) -> True`` for journals passing their Catalog tx in."""
    def authorize_db(db):
        fresh = _fresh_access(catalog, grant_name, projection)
        _check_on_db(db, fresh, grant_name, projection)
        return True

    return authorize_db


def _head_after(journal):
    try:
        head = journal.head_state()["local_head"]
    except Exception:
        return None
    return head if _pin(head) else None


def _uncertain(journal, decision=None, exc=None, *, applied=False):
    """Uncertain outcome; ``applied`` only when a local commit is confirmed.

    Confirmed means the journal author raised ``DisclosureUncertain``
    with ``applied is True`` or returned a decision for an allowed
    batch whose receipt then failed strict validation. The author's
    ``applied=None`` (commit outcome itself unknown) and every other
    path leave ``applied`` as None (unproven), never True.
    """
    error = PodScoringHistoryUncertainError(_ERROR)
    error.applied = True if applied else None
    error.registry_receipt = None
    reservation = getattr(exc, "reservation_id", None)
    error.reservation_id = reservation if _pin(reservation) else None
    head = getattr(exc, "local_head_after", None)
    if not _pin(head):
        head = decision.get("head_after") if isinstance(decision, Mapping) else None
    error.local_head_after = head if _pin(head) else _head_after(journal)
    return error


def _require_receipt(decision, journal):
    """Strict mandatory registry receipt; absence/breakage is uncertain."""
    receipt = decision.get("registry_receipt") \
        if isinstance(decision, Mapping) else None
    if not (isinstance(receipt, Mapping) and set(receipt) == {"seq", "head_sha256"}
            and type(receipt.get("seq")) is int and receipt["seq"] >= 0
            and _pin(receipt.get("head_sha256"))):
        raise _uncertain(journal, decision,
                         applied=bool(decision.get("allowed"))
                         if isinstance(decision, Mapping) else False)
    return dict(seq=receipt["seq"], head_sha256=receipt["head_sha256"])


def _discard_result_spools(result):
    """Delete scoring spool files; return True iff any deletion failed."""
    failed = False
    for values in result.get("history_values", {}).values():
        try:
            Path(values.path).unlink(missing_ok=True)
        except Exception:
            failed = True
    return failed


def score_and_disclose(rows, projection, *, catalog, grant_name, campaign,
                       keys, journal_root, registry,
                       expected_head_sha256, expected_registry_head,
                       expected_node_sha256=None, references,
                       general_vocabulary, terminal,
                       reuse_receipt, profile_headers, spool_dir):
    """Score one strict compact stream and publish it -- the only history path.

    Strict path is mandatory: the projection must carry approved
    targets and expected replay facts (fixed before any row is read),
    scoring runs through ``score_with_reverification`` with
    ``expected_replay_facts`` from the projection, and the issued
    result's ``replay_receipt`` is verified under ``scoring_sha256``
    before publication. Legacy/no-receipt results never publish here
    (they remain available only from low-level autonomous scoring).
    Internally calls ``score_with_reverification`` (fresh grant
    authorization + full reverification in a new transaction), fixes
    the calculation receipt from that issued result, authorizes
    grant/run/open-split afresh inside the journal reserve via its
    authorize hook, and publishes with the caller's externally
    tracked expected heads. Temporary scoring spools are deleted
    after the publication attempt in every outcome (success, refusal
    and uncertain alike); a cleanup failure on success surfaces as
    ``spool_cleanup_failed`` in the summary, on failure it is attached
    to the raised error without hiding it. Returns an operator-only
    summary with no selected profile, metrics or closed data.
    """
    _require(isinstance(projection, TrustedScoringProjection)
             and projection.expected_replay_facts is not None
             and bool(projection.approved_targets)
             and bool(projection.expected_refs)
             and _pin(projection.projection_sha256)
             and projection_digest(projection) == projection.projection_sha256)
    result = score_with_reverification(
        rows, projection, catalog=catalog, grant_name=grant_name,
        campaign=campaign, keys=keys,
        expected_node_sha256=expected_node_sha256,
        references=references, general_vocabulary=general_vocabulary,
        terminal=terminal, replay_terminal=rows,
        targets=projection.approved_targets, reuse_receipt=reuse_receipt,
        profile_headers=profile_headers, spool_dir=spool_dir)
    try:
        summary = _publish(result, projection, catalog=catalog,
                           grant_name=grant_name, journal_root=journal_root,
                           registry=registry,
                           expected_head_sha256=expected_head_sha256,
                           expected_registry_head=expected_registry_head)
    except PodScoringHistoryError as error:
        # Original outcome stays primary; cleanup failure is only noted.
        if _discard_result_spools(result):
            error.spool_cleanup_failed = True
        raise
    except Exception:
        error = PodScoringHistoryError(_ERROR)
        if _discard_result_spools(result):
            error.spool_cleanup_failed = True
        raise error from None
    summary["spool_cleanup_failed"] = _discard_result_spools(result)
    return summary


def _publish(result, projection, *, catalog, grant_name, journal_root,
             registry, expected_head_sha256, expected_registry_head):
    _require(isinstance(registry, PodDisclosureRegistry)
             and _pin(expected_head_sha256))
    # The registry must be bound to the very Catalog the grant checks
    # run against -- never a mix of config Catalog A with registry DB B.
    registry_catalog = getattr(registry, "_catalog", None)
    _require(registry_catalog is not None
             and Path(registry_catalog.file).resolve()
             == Path(catalog.file).resolve())
    candidates, cohort, receipt = _calculation_receipt(result, projection)
    split, population = projection.split_id, projection.manifest_sha256
    journal = PodDisclosureJournal.open(journal_root, split=split,
                                        population=population)
    state = journal.head_state()
    _lines, cohort_sha = _cohort_lines(cohort)
    _require(state["cohort_sha256"] == cohort_sha)
    identity = registry.identity_for(split=split, population=population,
                                     root=journal_root)
    _require(identity == composition_pin(cohort))
    # The one documented authorization path: authorize_db(db) -> True,
    # run by the registry inside its reserve/commit/no-op transactions.
    try:
        decision = journal.disclose(
            registry, candidates,
            expected_head_sha256=expected_head_sha256,
            expected_registry_head=expected_registry_head,
            authorize_db=_make_authorize_db(projection, catalog, grant_name))
    except DisclosureUncertain as exc:
        # Author's classification verbatim: applied only when the
        # author confirms the local commit (exc.applied is True).
        raise _uncertain(journal, exc=exc,
                         applied=getattr(exc, "applied", None) is True) from None
    except DisclosureError:
        # Proven refusal by the author's classification: nothing applied.
        raise PodScoringHistoryError(_ERROR) from None
    except PodScoringHistoryError:
        raise
    except Exception:
        # Any other unexpected failure after entering disclose --
        # including a crash while assembling the summary after a
        # commit -- is unproven. Never classified by message text or
        # by head movement (a foreign commit moves the head too).
        raise _uncertain(journal) from None
    try:
        journal_receipt = _require_receipt(decision, journal)
        return dict(
            schema=SCHEMA, status="research_only", eligible=False,
            audience="operator", suppressed=decision["suppressed"],
            allowed=list(decision["allowed"]),
            previously_released=list(decision["previously_released"]),
            batch_index=decision["batch_index"],
            head_before=decision["head_before"], head_after=decision["head_after"],
            registry_receipt=journal_receipt,
            population=population, split=split,
            frames=len(cohort), groups=len({frame.group for frame in cohort}),
            calculation_receipt=receipt,
            calculation_receipt_sha256=digest(receipt))
    except PodScoringHistoryError:
        raise
    except Exception:
        raise _uncertain(
            journal, decision,
            applied=bool(decision.get("allowed"))
            if isinstance(decision, Mapping) else False) from None


__all__ = [
    "SCHEMA", "PodScoringHistoryError", "PodScoringHistoryUncertainError",
    "score_and_disclose",
]
