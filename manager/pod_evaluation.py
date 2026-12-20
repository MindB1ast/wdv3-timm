"""Operator-local, read-only preflight. No claim, live attestation or dispatch.

The trusted operator supplies both the evaluation context and the independent
transfer decision, never request JSON. Pins describe one catalog read only;
they are neither a grant nor a substitute for rechecking before a future claim.
"""
import json
from dataclasses import asdict, dataclass

from wdv3_server.receipts import Environment

from . import optimizer_data as data, optimizer_store as store, pod_preparation as prep
from .optimizer_contract import (
    apply_changes, canonical, digest, plan_digest, profile_digest, snapshot_digest,
    validate_candidate, validate_snapshot, validate_versions,
)
from .optimizer_evaluation import EVALUATOR_VERSION
from .pod_scoring_catalog import _reconstruct_assignments


@dataclass(frozen=True, slots=True)
class ClosedTransferPermission:
    """Separate operator decision for these originals, final and destination."""
    split_id: str
    run_id: str
    manifest_sha256: str
    closed_snapshot_sha256: str
    final_sha256: str
    environment_sha256: str
    allow_closed_transfer: bool


@dataclass(frozen=True, slots=True)
class EvaluationPins:
    manifest_sha256: str
    final_sha256: str
    environment_sha256: str
    permission_sha256: str
    status = "research_only"
    eligible = False


def _require(condition):
    if not condition:
        raise data.AccessDenied("Pod evaluation preflight unavailable")


def _check_membership(db, record, campaign, keys, isolation, environment):
    manifest = json.loads(record["body"])
    evidence = prep.check_seal(db, record, manifest)
    _require(type(isolation) is prep.Isolation and type(isolation.prepare) is tuple)
    isolation.validate(campaign)
    _require(evidence["isolation"] == isolation.evidence_sha256
             and evidence["search_environment"] == asdict(isolation.search)
             and all(spec.challenge.isolation_sha256 == evidence["isolation"]
                     for spec in campaign.requests)
             and all(environment.separate_from(other)
                     for other in (*isolation.prepare, isolation.search)))

    source, reasons, provenance = prep._verified(db, campaign, keys)
    _require(all(evidence[k] == v for k, v in provenance.items())
             and evidence["decisions"] == digest(reasons)
             and record["source_digest"] == snapshot_digest(source))
    assignments = _reconstruct_assignments(db, source)
    expected_manifest = dict(
        schema_version=1, vocabulary_sha256=source["vocabulary_sha256"],
        source_digest=record["source_digest"], closed_snapshot=record["closed_snapshot"],
        groups=[[key, part] for key, part, _ in assignments],
        pod_preparation=digest(evidence),
    )
    _require(canonical(expected_manifest) == record["body"])

    # Check every alias before reducing to the one-per-pixel stored snapshots.
    expected = {}
    closed = []
    for key, part, frames in assignments:
        for frame in frames:
            _require(frame["id"] not in expected and frame["label_status"] == "unverified")
            expected[frame["id"]] = (key, part, frame["image_sha256"],
                                     frame["label_sha256"], canonical(frame))
            if part == "closed":
                closed.append(frame)
    for identity, *values in db.execute(
        """SELECT frame_id,group_key,part,image_sha256,label_sha256,frame_body
           FROM optimizer_split_frames WHERE split=?""", (record["id"],)
    ):
        _require(expected.pop(identity, None) == tuple(values))
    _require(not expected and closed)
    current = set()
    for key, _, history in data._groups(db, closed):
        _require(history == {"closed"})
        current.add(key)
    _require(current == {key for key, part, _ in assignments if part == "closed"})
    snapshot = validate_snapshot(data._subset(source, closed))
    stored = db.execute("SELECT body FROM optimizer_snapshots WHERE digest=?",
                        (record["closed_snapshot"],)).fetchone()
    _require(stored and stored[0] == canonical(snapshot)
             and snapshot_digest(snapshot) == record["closed_snapshot"])


def _check_final(db, record, run, pin, vocabulary):
    """Rebuild the Manager final from the linked completed attempt, without _pin's INSERT."""
    split = record["id"]
    row = db.execute(
        """SELECT a.changes,a.repeat_key,r.profile_digest,r.snapshot_digest,r.versions,
                  r.components,l.reused,a.run
           FROM optimizer_run_attempts l JOIN optimizer_attempts a ON a.id=l.attempt
           JOIN optimizer_repeats r ON r.attempt=a.id AND r.run=a.run AND r.repeat_key=a.repeat_key
           JOIN optimizer_run_splits b ON b.run=a.run
           WHERE l.run=? AND a.id=? AND b.split=? AND a.status='completed' AND r.state='completed'""",
        (run["id"], pin["attempt"], split),
    ).fetchone()
    _require(row and row["reused"] == int(row["run"] != run["id"]))
    _require(not db.execute(
        """SELECT 1 FROM optimizer_run_attempts l JOIN optimizer_attempts a ON a.id=l.attempt
           JOIN optimizer_run_splits b ON b.run=l.run
           WHERE b.split=? AND a.status IN ('reserved','running','unknown') LIMIT 1""",
        (split,),
    ).fetchone())
    versions = validate_versions(run["versions"])
    search = store.snapshot(db, run["snapshot_digest"])["snapshot"]
    _require(row["versions"] == canonical(versions)
             and row["snapshot_digest"] == run["snapshot_digest"] == digest(search))
    baseline = store.profile(db, run["profile_id"])
    regional = baseline["profile"]
    _require(regional["tagger"]["labels_sha256"] == vocabulary
             and profile_digest(regional) == baseline["digest"])
    plan = dict(schema_version=1, profile=regional, snapshot=search,
                hypothesis=run["hypothesis"], bounds=run["bounds"],
                budget=run["budget"], metric=run["metric"])
    _require(plan_digest(plan) == run["plan_digest"])
    changes = validate_candidate(json.loads(row["changes"]), run["bounds"], regional)
    candidate = apply_changes(regional, changes)
    profile = profile_digest(candidate)
    _require(profile == row["profile_digest"]
             and row["repeat_key"] == store._run_repeat_key(profile, run["snapshot_digest"], versions, split)
             and row["components"] == canonical(dict(profile=profile, snapshot=run["snapshot_digest"],
                                                      **versions)))
    full = dict(regional, detectors=[dict(d, enabled=False) for d in regional["detectors"]])
    frozen = dict(
        evaluator=EVALUATOR_VERSION, run=run["id"], attempt=pin["attempt"],
        closed_snapshot=record["closed_snapshot"], manifest=record["manifest_digest"],
        search_snapshot=run["snapshot_digest"], plan=run["plan_digest"],
        profiles=dict(full=full, regional_base=regional, candidate=candidate),
        metric=run["metric"], budget=run["budget"], versions=versions,
    )
    _require(pin["body"] == canonical(frozen) and pin["digest"] == digest(frozen))


def preflight(db, access, campaign, keys, *, isolation, environment, permission):
    """Read in one caller-owned transaction. Never expose per-frame failure details."""
    try:
        _require(db.in_transaction and type(permission) is ClosedTransferPermission
                 and permission.allow_closed_transfer is True and type(environment) is Environment)
        split = data._require_access(access, ("evaluation",))
        pin = db.execute(
            "SELECT * FROM optimizer_evaluation_finals WHERE split=? AND run=?",
            (split, access.run_id),
        ).fetchone()
        _require(pin and not db.execute(
            """SELECT 1 FROM optimizer_split_reveals WHERE split=?
               UNION ALL SELECT 1 FROM optimizer_evaluation_reports WHERE split=?""",
            (split, split),
        ).fetchone())
        record = data._split(db, split)
        expected = ClosedTransferPermission(split, access.run_id, record["manifest_digest"],
                                            record["closed_snapshot"], pin["digest"],
                                            environment.commitment, True)
        _require(permission == expected and type(access.run_id) is str)
        run = data._bound_run(db, access, ("evaluation",))
        _check_final(db, record, run, pin, campaign.inventory.vocabulary_sha256)
        _check_membership(db, record, campaign, keys, isolation, environment)
        return EvaluationPins(record["manifest_digest"], pin["digest"], environment.commitment,
                              digest(asdict(expected)))
    except Exception:
        raise data.AccessDenied("Pod evaluation preflight unavailable") from None
