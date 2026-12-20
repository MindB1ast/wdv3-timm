"""Trusted local Manager projection for pod scoring (task 3.4 catalog).

This operator-only module connects a *verified* Manager catalog
transaction to ``manager.pod_scoring.score_replay_stream``: it derives
every Manager-side pin the scorer needs from the sealed split itself,
inside one consistent transaction, and nothing else. It never reads
closed-split reference labels, never sends references or secrets
anywhere, and never fabricates a replay terminal: a caller without a
trusted replay receipt simply has no score to issue.

Verification performed by :func:`build_projection`, in order, all
against the same open transaction (the caller opens it, e.g. through
``manager.pod_api.search_access(..., write=True)`` for a pod-only
grant, and passes the resulting scope):

- search-only access: the access context must be bound to the
  ``queue`` surface and its run must be bound to this split with a
  matching search snapshot (``optimizer_data._bound_run``), and the
  split must still be open (``assert_search_open``);
- the real seal: ``optimizer_data._split`` + ``pod_preparation``
  ``check_seal`` re-verify manifest digest, the immutable pin,
  prepare-batch receipts and the evidence digest chain;
- independently reconstructed composition: ``pod_preparation``
  ``_verified`` re-verifies the signed prepare receipts against the
  operator keys and rebuilds the source snapshot from receipt facts;
  the split algorithm (grouping by identity tokens, seed ``959816``,
  20% closed) is then re-run with the strict seal-time history --
  ``_fresh`` required empty splits/runs/reveals at seal, so only the
  pilot pixel registry counts; later splits or reveals cannot move
  assignments. The rebuilt source digest, decisions digest, group
  assignments and manifest groups must all match the sealed record,
  and manifest vocabulary must equal campaign inventory vocabulary
  (and the plan's, checked below);
- DB agreement: every ``optimizer_split_frames`` row (all parts) must
  match the reconstructed assignment for its frame -- group_key,
  part, image/label pins and stored frame body -- with no missing or
  extra rows. Only pinned token metadata of closed rows participates;
  closed reference labels are never read;
- search snapshot and entries: ``search_snapshot`` must still equal
  the unique eligible search composition, the snapshot pin is taken
  from that trusted snapshot, eligible entries are rebuilt from the
  campaign inventory originals with their split refs (as in
  ``search_entries``), and the caller's source ``Plan`` must match
  those entries, the manifest digest, the vocabulary pin and the
  source-profile digest list (``check_manifest`` included);
- the group-assignments pin is computed from the *reconstructed*
  assignments, not from caller-supplied rows, so a group_key
  permutation in the DB rows or in downstream copies refuses.

Expected pins are therefore never computed from the same unverified
input they are meant to check: manifest/snapshot/assignments come
from the sealed DB record and the receipt-verified reconstruction.

Issuance re-verifies in a *new* transaction: :func:`score_with_reverification`
consumes the compact stream with no catalog transaction open, then
loads a fresh ``OptimizerAccess`` from the operator catalog storage
(captured grants are never trusted), enters
``search_access(fresh, grant, surface="queue", write=True)``, checks
the yielded grant/run/split against the recorded binding, and re-runs
the full verification before returning anything. A refusal there
deletes the spool files the scoring pass just wrote (a cleanup
failure is itself a loud refusal) -- no result reaches the caller.
The catalog is never held locked across the computation.

External dependencies (all caller-supplied, none opened here): an
open Manager catalog transaction containing the sealed pod split, run
and grant bindings; the campaign plus its operator-held prepare keys
(used only locally for receipt verification); the source ``Plan`` and
source profile dicts from the verified archive header records; and,
at scoring time, search-reference labels, the vocabulary CSV bytes,
primary/replay terminals, targets and reuse headers from their own
verified sources. The live-node attestation of ``authorize_search``
(transport probe) is deliberately not reproduced: this catalog derives
a local projection only and sends nothing to any node.
"""
import copy
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from wdv3_server.contract import Plan, digest as contract_digest
from wdv3_server.manifest import Original, check_manifest
from wdv3_server.receipts import Environment

from . import optimizer_data as data
from . import pod_preparation as prep
from .optimizer_contract import digest, profile_digest, snapshot_digest, validate_profile
from .pod_metrics import group_assignments_sha256
from .pod_scoring import TargetBinding, score_replay_stream


class PodScoringCatalogError(ValueError):
    """Generic refusal. Messages carry no frame keys, refs or secrets."""


_ERROR = "Trusted pod scoring projection unavailable"


def _require(ok):
    if not ok:
        raise PodScoringCatalogError(_ERROR)


def _pin(value):
    return isinstance(value, str) and len(value) == 64 \
        and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class ApprovedTarget:
    """One operator-approved replay target: cohort code + raw profile dict.

    The catalog validates the profile, pins its digest and derives the
    expected replay weights by compatibility with the pinned source
    profiles under ``source_plan.profiles_sha256`` (whole tagger
    signature, labels bound to the manifest vocabulary, only enabled
    YOLO Person/Face detectors with matching confidence/classes/
    wd_view) before any row is read.
    """

    code: str
    profile: dict


def _tagger_signature(validated):
    """Replay resolution's tagger identity: model, weights, labels, preprocess."""
    tagger = validated["tagger"]
    return digest([tagger["model"], tagger["weights_sha256"],
                   tagger["labels_sha256"], tagger["preprocess"]])


def _approved_facts(approved, filter_version, source_profiles,
                    vocabulary_sha256):
    """Validate approved targets; return (bindings, frozen expected facts).

    Compatibility is resolved against *all* pinned source profiles
    (the set ``source_plan.profiles_sha256`` digests), never by
    position or name: a target's whole tagger signature must match a
    source profile, its labels pin must equal the manifest vocabulary,
    and every enabled detector must be a YOLO Person/Face whose
    confidence/classes/wd_view match a same-named source detector with
    a single unambiguous weight pin.
    """
    if approved is None and filter_version is None:
        return (), None
    _require(approved is not None and _pin(filter_version))
    _require(not isinstance(approved, (str, bytes, Mapping))
             and isinstance(approved, Iterable))
    items = tuple(approved)
    _require(bool(items))
    sources = [validate_profile(copy.deepcopy(p)) for p in source_profiles]
    _require(bool(sources))
    # Every pinned source is checked, including ones no target uses:
    # labels bound to the manifest vocabulary, WD weight pinned, and
    # only enabled YOLO Person/Face detectors with pinned weights
    # (mirrors replay._Spec: enabled SAM/other detectors never archive).
    for source in sources:
        _require(source["tagger"]["labels_sha256"] == vocabulary_sha256
                 and _pin(source["tagger"]["weights_sha256"]))
        for detector in source["detectors"]:
            if not detector["enabled"]:
                continue
            _require(detector["kind"] == "yolo"
                     and detector["name"].lower() in ("person", "face")
                     and _pin(detector.get("model_sha256")))
    # One archive, one WD identity (replay validates a single model
    # identity per archive): differing WD weights across pinned
    # sources refuse, even if a target matches one of them.
    _require(len({s["tagger"]["weights_sha256"] for s in sources}) == 1)
    bindings, fact_targets, codes = [], [], set()
    for raw in items:
        if isinstance(raw, ApprovedTarget):
            code, profile = raw.code, raw.profile
        else:
            _require(isinstance(raw, Mapping) and set(raw) == {"code", "profile"})
            code, profile = raw["code"], raw["profile"]
        _require(type(code) is str and code not in codes)
        codes.add(code)
        validated = validate_profile(copy.deepcopy(profile))
        _require(validated["tagger"]["labels_sha256"] == vocabulary_sha256)
        matched = [s for s in sources
                   if _tagger_signature(s) == _tagger_signature(validated)]
        _require(bool(matched))
        wd_pin = validated["tagger"]["weights_sha256"]
        _require(_pin(wd_pin))
        detectors = {}
        for detector in validated["detectors"]:
            if not detector["enabled"]:
                continue
            _require(detector["kind"] == "yolo"
                     and detector["name"].lower() in ("person", "face"))
            candidates = {
                sd["model_sha256"] for s in matched for sd in s["detectors"]
                if sd["enabled"] and sd["name"] == detector["name"]
                and sd["kind"] == "yolo"
                and sd["confidence"] == detector["confidence"]
                and sd["classes"] == detector["classes"]
                and sd["wd_view"] == detector["wd_view"]
                and sd.get("model_sha256")}
            _require(len(candidates) == 1)
            det_pin = next(iter(candidates))
            if detector.get("model_sha256"):
                _require(detector["model_sha256"] == det_pin)
            detectors[detector["name"]] = det_pin
        binding = TargetBinding(code, profile_digest(validated), validated["name"])
        bindings.append(binding)
        fact_targets.append(dict(
            profile_sha256=binding.profile_sha256,
            profile_name=binding.profile_name,
            weights={"wd": wd_pin, "detectors": detectors}))
    _require("A" in codes)
    return tuple(bindings), {"filter_version": filter_version,
                             "targets": tuple(fact_targets)}


@dataclass(frozen=True)
class TrustedScoringProjection:
    """Frozen Manager-side inputs for one ``score_replay_stream`` call.

    ``projection_sha256`` canonicalizes every field above (manifest,
    pins, split rows with bodies, source plan/entries/profiles as
    data, split/run/grant binding) at build time; reverification
    re-derives it independently and compares, so mutating any nested
    structure after the build is detected rather than absorbed.
    """

    manifest: dict
    manifest_sha256: str
    vocabulary_sha256: str
    search_snapshot_sha256: str
    group_assignments_sha256: str
    split_frames: tuple
    source_plan: object
    source_entries: tuple
    source_profiles: tuple
    control_groups: int
    split_id: str
    run_id: str
    grant_name: object = None
    projection_sha256: str = ""
    approved_targets: tuple = ()
    approved_profiles: tuple = ()
    expected_replay_facts: object = None
    expected_refs: tuple = ()
    _search_frame_ids: tuple = field(default=(), repr=False)

    def frame_id_for_ref(self, ref):
        for row in self.split_frames:
            if row["ref"] == ref:
                return row["frame_id"]
        raise PodScoringCatalogError(_ERROR)

    def scoring_kwargs(self, *, references, general_vocabulary, terminal,
                       replay_terminal, targets, reuse_receipt,
                       profile_headers, spool_dir):
        """Assemble ``score_replay_stream`` kwargs from this projection.

        Every caller-side input (search references, vocabulary bytes,
        terminals, targets, reuse headers, spool directory) is a
        required keyword: without them there is no call, hence no
        fabricated success path.
        """
        kwargs = dict(
            manifest=copy.deepcopy(self.manifest),
            manifest_sha256=self.manifest_sha256,
            vocabulary_sha256=self.vocabulary_sha256,
            search_snapshot_sha256=self.search_snapshot_sha256,
            group_assignments_sha256=self.group_assignments_sha256,
            split_frames=[dict(row, frame_body=copy.deepcopy(row["frame_body"]))
                          for row in self.split_frames],
            source_plan=self.source_plan,
            source_entries=self.source_entries,
            source_profiles=copy.deepcopy(self.source_profiles),
            references=references,
            general_vocabulary=general_vocabulary,
            terminal=terminal,
            replay_terminal=replay_terminal,
            targets=targets,
            reuse_receipt=reuse_receipt,
            profile_headers=profile_headers,
            spool_dir=spool_dir,
            control_groups=self.control_groups)
        if self.expected_replay_facts is not None:
            kwargs["expected_replay_facts"] = copy.deepcopy(
                self.expected_replay_facts)
        return kwargs


def projection_digest(projection):
    """Canonical SHA-256 over every frozen projection field.

    Covers the manifest, all pins, split rows with bodies, the source
    plan and entries as data, source profiles, control count and the
    split/run/grant binding. Recomputed independently at every
    re-verification and compared with the recorded value.
    """
    return digest(dict(
        manifest=projection.manifest,
        manifest_sha256=projection.manifest_sha256,
        vocabulary_sha256=projection.vocabulary_sha256,
        search_snapshot_sha256=projection.search_snapshot_sha256,
        group_assignments_sha256=projection.group_assignments_sha256,
        split_frames=[[row["ref"], row["frame_id"], row["group_key"],
                       row["part"], row["image_sha256"], row["label_sha256"],
                       row["frame_body"]] for row in projection.split_frames],
        source_plan=asdict(projection.source_plan),
        source_entries=[asdict(entry) for entry in projection.source_entries],
        source_profiles=copy.deepcopy(list(projection.source_profiles)),
        control_groups=projection.control_groups,
        split_id=projection.split_id, run_id=projection.run_id,
        grant_name=projection.grant_name,
        approved_targets=[asdict(b) for b in projection.approved_targets],
        approved_profiles=copy.deepcopy(list(projection.approved_profiles)),
        expected_replay_facts=copy.deepcopy(projection.expected_replay_facts),
        expected_refs=list(projection.expected_refs)))


def build_projection(db, access, campaign, keys, *, source_plan,
                     source_profiles, expected_node_sha256=None,
                     grant_name=None, approved_targets=None,
                     expected_filter_version=None):
    """Verify the sealed split in ``db``'s transaction; freeze projection.

    ``db`` must already be inside a Manager catalog transaction (the
    caller opens it, e.g. via ``pod_api.search_access`` for a pod-only
    grant, yielding the queue access scope used here). ``campaign``
    and ``keys`` are the operator's prepare campaign and its keys,
    used only inside this call for receipt verification.
    """
    try:
        return _build(db, access, campaign, keys, source_plan=source_plan,
                      source_profiles=source_profiles,
                      expected_node_sha256=expected_node_sha256,
                      grant_name=grant_name,
                      approved_targets=approved_targets,
                      expected_filter_version=expected_filter_version)
    except PodScoringCatalogError:
        raise
    except Exception:
        raise PodScoringCatalogError(_ERROR) from None


def _reconstruct_assignments(db, source):
    """Re-run the split algorithm (seed 959816, 20% closed) post-seal.

    Reproduces the seal-time inputs strictly: at seal, ``_fresh``
    required empty splits/runs/reveals, so history contained no split
    or legacy rows and no revealed identities -- only the pilot pixel
    registry registered before provisioning. Later splits, reveals or
    legacy runs in the catalog therefore cannot change assignments;
    current-state permissions are still checked separately by
    ``_bound_run``/``search_snapshot`` in :func:`_build`.
    """
    data._unique_pixels(source["frames"])
    parents = {}

    def root(token):
        parents.setdefault(token, token)
        while parents[token] != token:
            parents[token] = parents[parents[token]]
            token = parents[token]
        return token

    def connect(tokens):
        first, *rest = sorted(tokens)
        for token in rest:
            parents[root(token)] = root(first)
        return first

    verified = dict(db.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
    registry_tokens = set()
    for image in data.REVEALED_PILOT_IMAGE_SHA256:
        pixel = verified.get(image)
        _require(pixel is not None)
        registry_tokens.update({("image", image), ("pixel", pixel)})
    current = [(connect(data._tokens(frame)), frame) for frame in source["frames"]]
    history = {}
    for token in registry_tokens:
        history.setdefault(root(token), set()).add("analysis")
    groups = {}
    for token, frame in current:
        groups.setdefault(root(token), []).append(frame)
    resolved = []
    for key, members in groups.items():
        group_key = digest(sorted(set().union(*map(data._tokens, members))))
        resolved.append((group_key, members, history.get(key, set())))
    _require(all("closed" not in history for _, _, history in resolved))
    eligible = [key for key, _, history in resolved if not history]
    searchable = [key for key, _, history in resolved if "analysis" not in history]
    count = min(max(1, round(len(eligible) * 0.2)), len(searchable) - 1)
    _require(count >= 1 and eligible)
    closed = set(sorted(eligible, key=lambda key: digest(["959816", key]))[:count])
    assignments = []
    for key, members, history in sorted(resolved):
        part = "analysis" if "analysis" in history else \
            "closed" if key in closed else "search"
        assignments.append((key, part, members))
    _require(all(part != "analysis" for _, part, _ in assignments))
    search = sum(len(frames) for _, part, frames in assignments if part == "search")
    closed_count = sum(1 for _, part, _ in assignments if part == "closed")
    _require(search >= 100 and closed_count >= 20
             and closed_count == round(len(assignments) * 0.2))
    return assignments


def _build(db, access, campaign, keys, *, source_plan, source_profiles,
           expected_node_sha256, grant_name=None, approved_targets=None,
           expected_filter_version=None):
    _require(getattr(db, "in_transaction", False) is True
             and isinstance(access, data.AccessContext)
             and isinstance(campaign, prep.Campaign)
             and type(keys) is tuple
             and type(source_profiles) is tuple and source_profiles
             and all(type(p) is dict for p in source_profiles)
             and (grant_name is None
                  or (type(grant_name) is str and bool(grant_name))))
    # Approved targets are materialized exactly once, here (a generator
    # input is consumed a single time and reused for facts + profiles).
    approved_items = (() if approved_targets is None
                      else tuple(approved_targets))
    # Access/grant/run: queue surface, run bound to this split, and the
    # run's snapshot still equals the trusted search snapshot.
    run = data._bound_run(db, access, ("queue",))
    data.assert_search_open(db, access.split_id)
    record = data._split(db, access.split_id)
    manifest = json.loads(record["body"])
    _require(isinstance(manifest, dict) and "pod_preparation" in manifest
             and manifest.get("vocabulary_sha256")
             == campaign.inventory.vocabulary_sha256)
    # Approved targets/facts are fixed from the manifest vocabulary
    # before any replay row is read or any entry leaves this call.
    bindings, facts = _approved_facts(
        approved_items if approved_targets is not None else None,
        expected_filter_version, source_profiles,
        manifest["vocabulary_sha256"])
    evidence = prep.check_seal(db, record, manifest)
    pinned = Environment(**evidence["search_environment"])
    if expected_node_sha256 is not None:
        _require(pinned.node == expected_node_sha256)
    _require(all(s.challenge.isolation_sha256 == evidence["isolation"]
                 for s in campaign.requests))

    # Independent reconstruction from verified prepare receipts.
    # (prep.plan_split cannot run post-seal: its _fresh gate requires an
    # empty splits table, and _assign_groups would see this very split in
    # its own history. _verified has no such gate; assignments below are
    # rebuilt with this split excluded from history -- exactly the
    # pre-seal inputs the algorithm originally saw.)
    source, reasons, provenance = prep._verified(db, campaign, keys)
    _require(all(evidence[k] == value for k, value in provenance.items()))
    assignments = _reconstruct_assignments(db, source)
    _require(snapshot_digest(source) == record["source_digest"]
             and digest(reasons) == evidence["decisions"]
             and manifest.get("groups") == [[key, part]
                                             for key, part, _ in assignments]
             and manifest.get("source_digest") == record["source_digest"]
             and manifest.get("closed_snapshot") == record["closed_snapshot"])

    # DB agreement over the full split projection (all parts, metadata only).
    rows = db.execute(
        """SELECT ref,frame_id,group_key,part,image_sha256,label_sha256,frame_body
           FROM optimizer_split_frames WHERE split=? ORDER BY frame_id""",
        (access.split_id,)).fetchall()
    by_id = {}
    for row in rows:
        _require(row["frame_id"] not in by_id)
        by_id[row["frame_id"]] = row
    expected_count = sum(len(frames) for _, _, frames in assignments)
    _require(len(rows) == expected_count)
    for group_key, part, frames in assignments:
        for frame in frames:
            row = by_id.get(frame["id"])
            _require(row is not None and row["group_key"] == group_key
                     and row["part"] == part
                     and row["image_sha256"] == frame["image_sha256"]
                     and row["label_sha256"] == frame.get("label_sha256")
                     and json.loads(row["frame_body"]) == frame)

    # Trusted search snapshot + eligible entries (mirrors search_entries,
    # minus the live transport probe, which attests a node, not data).
    snapshot = data.search_snapshot(db, access.split_id)
    snapshot_pin = snapshot_digest(snapshot)
    _require(run["snapshot_digest"] == snapshot_pin)
    expected_source = {frame["id"]: frame for frame in source["frames"]}
    eligible = data._eligible_frames(db, access.split_id, "search")
    _require(len(eligible) >= 100
             and all(expected_source.get(frame["id"]) == frame
                     for frame, _ref in eligible))
    originals = {f"{c.post_id}.{c.original.ext}": c.original
                 for c in campaign.inventory.candidates}
    entries = []
    for frame, ref in eligible:
        original = originals.get(frame["id"])
        _require(original is not None
                 and original.image_sha256 == frame["image_sha256"])
        entries.append(replace(original, ref=ref))
    entries = tuple(entries)

    # The caller's source Plan must bind exactly these entries/profiles.
    _require(type(source_plan) is Plan and source_plan.role == "search"
             and source_plan.partition == "search"
             and source_plan.split_sha256 == record["manifest_digest"]
             and source_plan.vocabulary_sha256 == manifest["vocabulary_sha256"]
             and source_plan.inputs == tuple(e.commitment for e in entries)
             and source_plan.profiles_sha256
             == contract_digest(list(source_profiles)))
    check_manifest(source_plan, entries)

    search_rows = [dict(ref=row["ref"], frame_id=row["frame_id"],
                        group_key=row["group_key"], part=row["part"],
                        image_sha256=row["image_sha256"],
                        label_sha256=row["label_sha256"],
                        frame_body=copy.deepcopy(json.loads(row["frame_body"])))
                   for row in rows if row["part"] == "search"]
    reconstructed = [dict(frame_id=frame["id"], group_key=group_key,
                          part="search")
                     for group_key, part, frames in assignments
                     if part == "search" for frame in frames]
    assignments_pin = group_assignments_sha256(reconstructed)
    _require(group_assignments_sha256(search_rows) == assignments_pin)
    control_groups = sum(1 for _, part, _ in assignments if part == "closed")
    frozen_profiles = copy.deepcopy(tuple(source_profiles))
    projection = TrustedScoringProjection(
        manifest=copy.deepcopy(manifest),
        manifest_sha256=record["manifest_digest"],
        vocabulary_sha256=manifest["vocabulary_sha256"],
        search_snapshot_sha256=snapshot_pin,
        group_assignments_sha256=assignments_pin,
        split_frames=tuple(search_rows),
        source_plan=source_plan,
        source_entries=entries,
        source_profiles=frozen_profiles,
        control_groups=control_groups,
        split_id=access.split_id,
        run_id=access.run_id,
        grant_name=grant_name,
        projection_sha256="",
        approved_targets=bindings,
        approved_profiles=tuple(
            copy.deepcopy(raw["profile"] if isinstance(raw, Mapping) else raw.profile)
            for raw in approved_items),
        expected_replay_facts=copy.deepcopy(facts),
        expected_refs=tuple(entry.ref for entry in entries),
        _search_frame_ids=tuple(frame["id"] for frame, _ref in eligible))
    return replace(projection, projection_sha256=projection_digest(projection))


def reverify_projection(projection, db, access, campaign, keys, *,
                        expected_node_sha256=None):
    """Re-derive the projection in a fresh transaction and compare exactly.

    Runs the full :func:`build_projection` verification again (grant/run
    binding, queue rights, search still open, seal, receipts, strict
    reconstruction, DB agreement, snapshot and plan pins) against the
    frozen ``projection``. Any drift -- including a search closed or a
    reveal written after the projection was built -- refuses.
    """
    try:
        _require(access.split_id == projection.split_id
                 and access.run_id == projection.run_id)
        derived = _build(
            db, access, campaign, keys,
            source_plan=projection.source_plan,
            source_profiles=projection.source_profiles,
            expected_node_sha256=expected_node_sha256,
            grant_name=projection.grant_name,
            approved_targets=tuple(
                ApprovedTarget(binding.code, profile)
                for binding, profile in zip(projection.approved_targets,
                                            projection.approved_profiles))
            if projection.approved_targets else None,
            expected_filter_version=(
                projection.expected_replay_facts["filter_version"]
                if projection.expected_replay_facts is not None else None))
        _require(derived.manifest == projection.manifest
                 and derived.manifest_sha256 == projection.manifest_sha256
                 and derived.vocabulary_sha256 == projection.vocabulary_sha256
                 and derived.search_snapshot_sha256
                 == projection.search_snapshot_sha256
                 and derived.group_assignments_sha256
                 == projection.group_assignments_sha256
                 and derived.split_frames == projection.split_frames
                 and derived.source_plan == projection.source_plan
                 and derived.source_entries == projection.source_entries
                 and derived.source_profiles == projection.source_profiles
                 and derived.control_groups == projection.control_groups
                 and derived.split_id == projection.split_id
                 and derived.run_id == projection.run_id
                 and derived.grant_name == projection.grant_name
                 and derived.approved_targets == projection.approved_targets
                 and derived.approved_profiles == projection.approved_profiles
                 and derived.expected_replay_facts
                 == projection.expected_replay_facts
                 and derived.expected_refs == projection.expected_refs
                 and derived.projection_sha256 == projection.projection_sha256)
        return derived
    except PodScoringCatalogError:
        raise
    except Exception:
        raise PodScoringCatalogError(_ERROR) from None


def _discard_result_spools(result):
    """Delete result spool files; any failure is a loud generic refusal.

    Cleanup errors are never swallowed silently: if a spool cannot be
    removed, this raises ``PodScoringCatalogError`` with the generic
    message (no paths or contents) instead of issuing anything.
    """
    failed = False
    for values in result.get("history_values", {}).values():
        try:
            Path(values.path).unlink(missing_ok=True)
        except Exception:
            failed = True
    _require(not failed)


def score_with_reverification(rows, projection, *, catalog, grant_name,
                              campaign, keys, expected_node_sha256=None,
                              references, general_vocabulary, terminal,
                              replay_terminal, targets, reuse_receipt,
                              profile_headers, spool_dir):
    """Score lock-free, then reauthorize fresh and reverify before issuing.

    The single documented final-authorization path: a *fresh*
    ``OptimizerAccess`` is loaded from the operator catalog storage
    (captured grants are never trusted), its config entry for
    ``grant_name`` must be the pod-only grant for this split, and
    ``pod_api.search_access(fresh, grant_name, surface="queue",
    write=True)`` must yield the recorded run. Only then is the full
    reverification run inside that transaction. On any refusal the
    just-written spool files are deleted and nothing is returned; a
    spool that cannot be deleted is itself a refusal.
    """
    _require(_pin(projection.projection_sha256)
             and projection_digest(projection) == projection.projection_sha256)
    result = score_replay_stream(
        rows, **projection.scoring_kwargs(
            references=references, general_vocabulary=general_vocabulary,
            terminal=terminal, replay_terminal=replay_terminal,
            targets=targets, reuse_receipt=reuse_receipt,
            profile_headers=profile_headers, spool_dir=spool_dir))
    try:
        _require(projection.grant_name is not None
                 and grant_name == projection.grant_name)
        from . import pod_api
        fresh = pod_api.access_from_storage(catalog)
        grant = fresh.grants.get(grant_name)
        _require(grant is not None and grant.get("pod_only") is True
                 and grant.get("split_id") == projection.split_id)
        with pod_api.search_access(fresh, grant_name, surface="queue",
                                   write=True) as (db, scope, run_id):
            _require(run_id == projection.run_id
                     and scope.run_id == projection.run_id
                     and scope.split_id == projection.split_id)
            reverify_projection(projection, db, scope, campaign, keys,
                                expected_node_sha256=expected_node_sha256)
    except PodScoringCatalogError:
        _discard_result_spools(result)
        raise
    except Exception:
        _discard_result_spools(result)
        raise PodScoringCatalogError(_ERROR) from None
    return result


__all__ = [
    "ApprovedTarget", "PodScoringCatalogError", "TrustedScoringProjection",
    "build_projection", "projection_digest", "reverify_projection",
    "score_with_reverification",
]
