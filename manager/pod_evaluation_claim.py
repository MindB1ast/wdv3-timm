"""Operator-only one-shot barrier. No dispatch, recovery grant or search route.

The independent pins, request ID, plan and local file mapping belong to the
operator. Only a later submit can assign a server job ID.
No live verifier is installed. A future verifier must hold isolation and an
immutable input lease through commit; stat checks alone cannot provide that.
"""
import json
import os
import secrets
import stat
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from pathlib import Path

from wdv3_server.contract import Plan, digest as wire_digest, is_hex, require
from wdv3_server.manifest import check_manifest
from wdv3_server.receipts import Environment

from . import optimizer_data as data, pod_evaluation as evaluation, pod_preparation as prep
from .catalog import Catalog
from .optimizer_contract import canonical, digest, validate_versions


@dataclass(frozen=True, slots=True)
class _LiveEvidence:
    nonce: str
    binding_sha256: str
    environment: Environment
    server_versions_sha256: str
    observed_versions: dict
    evidence_sha256: str


def _operator_lease(*, nonce, binding_sha256, environment, paths):
    """Reserved for independent live verification, never a caller assertion."""
    raise data.AccessDenied("Live operator verification unavailable")


def _stamp(info):
    require(stat.S_ISREG(info.st_mode))
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _current(path):
    require(path.is_absolute() and path.resolve(strict=True) == path)
    return _stamp(path.lstat())


def _verify_files(files):
    # Snapshot all names first, including aliases. Recheck earlier files even
    # when only a later file changes while streaming the batch.
    stamps = tuple(_current(path) for path, _, _ in files)
    for (path, expected, size), before in zip(files, stamps, strict=True):
        require(is_hex(expected, 64) and (size is None or before[2] == size))
        with path.open("rb") as stream:
            opened = _stamp(os.fstat(stream.fileno()))
            # Windows fstat and lstat can report different ctime semantics.
            # Compare identity and size across APIs, full timestamps within each.
            require(opened[:3] == before[:3] if os.name == "nt" else opened == before)
            require(file_digest(stream, "sha256").hexdigest() == expected)
            require(_stamp(os.fstat(stream.fileno())) == opened)
        require(_current(path) == before)
    return stamps


def _inputs(db, split, campaign, plan, paths):
    rows = data._frames(db, split, "closed")
    frames = [frame for frame, _ in rows]
    refs = {frame["id"]: ref for frame, ref in rows}
    originals = {f"{c.post_id}.{c.original.ext}": c.original for c in campaign.inventory.candidates}
    entries = tuple(replace(originals[f["id"]], ref=refs[f["id"]])
                    for f in data._unique_pixels(frames))
    check_manifest(plan, entries)
    # Inventory.snapshot can drop duplicate encodings even before seal. The
    # preflight authenticated these receipts in this same writer transaction.
    pixels = {f["pixel_sha256"]: f for f in frames}
    facts = {f["ref"]: f for _, receipt in prep._evidence(db) for f in receipt["frames"]}
    for candidate in campaign.inventory.candidates:
        original = candidate.original
        key = f"{candidate.post_id}.{original.ext}"
        pixel = facts[original.ref]["pixel_sha256"]
        if pixel in pixels and key not in refs:
            representative = pixels[pixel]
            require(candidate.label_sha256 == representative["label_sha256"])
            frames.append(dict(representative, id=key, image_sha256=original.image_sha256))
    require(all(history == {"closed"} for _, _, history in data._groups(db, frames)))
    require(type(paths) is dict and set(paths) == {f["id"] for f in frames})
    files = []
    identities = set()
    for frame in frames:
        key = frame["id"]
        require(type(paths[key]) is tuple and len(paths[key]) == 2)
        image, label = paths[key]
        files.append((Path(image), frame["image_sha256"], originals[key].size))
        files.append((Path(label), frame["label_sha256"], None))
        identities.update(data._tokens(frame))
    return tuple(files), identities


def _claim(catalog, access, campaign, keys, *, isolation, environment, permission,
           pins, operator_request_id, plan, approved_plan_sha256, server_versions_sha256, paths):
    """Return only a receipt digest after the Catalog writer has committed."""
    try:
        require(type(catalog) is Catalog and type(pins) is evaluation.EvaluationPins)
        require(is_hex(operator_request_id) and is_hex(server_versions_sha256, 64))
        require(type(plan) is Plan and is_hex(approved_plan_sha256, 64))
        plan = Plan(**asdict(plan))
        require(plan.role == "evaluate" and plan.partition == "closed"
                and plan.sha256 == approved_plan_sha256
                and plan.versions_sha256 == server_versions_sha256)
        committed = None
        with ExitStack() as leases:
            with catalog.open(write=True) as db:  # BEGIN IMMEDIATE; owns commit
                actual = evaluation.preflight(
                    db, access, campaign, keys, isolation=isolation,
                    environment=environment, permission=permission)
                require(actual == pins and plan.split_sha256 == actual.manifest_sha256
                        and plan.vocabulary_sha256 == campaign.inventory.vocabulary_sha256)
                split = access.split_id
                final = json.loads(db.execute(
                    "SELECT body FROM optimizer_evaluation_finals WHERE split=? AND run=?",
                    (split, access.run_id)).fetchone()[0])
                profiles = [final["profiles"][k] for k in ("full", "regional_base", "candidate")]
                final_versions_sha256 = digest(final["versions"])
                require(plan.profiles_sha256 == wire_digest(profiles)
                        and server_versions_sha256 != final_versions_sha256)
                prepare_ids = {row[0] for row in db.execute("SELECT job FROM pod_preparation_batches")}
                for spec in campaign.requests:
                    prepare_ids.update((spec.plan.session_id, spec.challenge.nonce))
                require(operator_request_id != plan.session_id
                        and prepare_ids.isdisjoint((operator_request_id, plan.session_id)))
                files, identities = _inputs(db, split, campaign, plan, paths)
                binding = dict(schema="pod-evaluation-claim-v1", split=split, run=access.run_id,
                               operator_request_id=operator_request_id, plan_sha256=plan.sha256, pins=asdict(actual),
                               closed_snapshot=final["closed_snapshot"], isolation=isolation.evidence_sha256,
                               profiles_sha256=plan.profiles_sha256, server_versions_sha256=server_versions_sha256,
                               final_versions_sha256=final_versions_sha256)
                nonce = secrets.token_hex(32)
                live = leases.enter_context(_operator_lease(
                    nonce=nonce, binding_sha256=digest(binding), environment=environment,
                    paths=tuple(path for path, _, _ in files)))
                require(type(live) is _LiveEvidence and live.nonce == nonce
                        and live.binding_sha256 == digest(binding)
                        and type(live.environment) is Environment and live.environment == environment
                        and is_hex(live.server_versions_sha256, 64)
                        and live.server_versions_sha256 == server_versions_sha256
                        and type(live.observed_versions) is dict
                        and canonical(validate_versions(live.observed_versions)) == canonical(final["versions"])
                        and is_hex(live.evidence_sha256, 64))
                stamps = _verify_files(files)
                receipt = dict(binding, nonce=nonce, evidence_sha256=live.evidence_sha256)
                reason = canonical(receipt)
                # The immutable split PK is the one-shot lock, including on lost ACK.
                result = db.execute(
                    "INSERT INTO optimizer_split_reveals(split,source,reason) VALUES(?,?,?)",
                    (split, "evaluation", reason))
                require(result.rowcount == 1)
                identity_reason = "pod-evaluation-claim-v1:" + digest(receipt)
                data.reveal_identities(db, identities, source="evaluation", split_id=split,
                                       reason=identity_reason)
                recorded = db.execute(
                    "SELECT kind,content_hash FROM optimizer_revealed WHERE split=? AND source=? AND reason=?",
                    (split, "evaluation", identity_reason))
                require({tuple(row) for row in recorded} == identities)
                require(tuple(_current(path) for path, _, _ in files) == stamps)
            committed = digest(receipt)
        # A lease may suppress an exception from validation or COMMIT in
        # __exit__. Only normal completion of the inner writer sets this.
        require(committed is not None)
        return committed
    except Exception:
        raise data.AccessDenied("Pod evaluation claim unavailable") from None
