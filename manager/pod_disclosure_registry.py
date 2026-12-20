"""Trusted disclosure-history registry anchored in the Manager catalog DB.

This registry is the operator-side anchor for pod cohort disclosure
history (task 3.4). It lives *only* inside the existing operator
``manager.catalog.Catalog`` database: the constructor takes a ``Catalog``
instance, never a path, and every table is created in that database.
It holds no cohort values, performs no disclosure decision and publishes
nothing to an agent; every result stays ``research_only``.

Stable identity: one history identity per *composition* -- the set of
frame images and their overlap partition (groups), canonicalised as a
sorted partition of image SHA-256 pins. Split name, population pin,
journal root, frame keys, group names, label pins and sizes are *not*
part of the identity, so the same composition keeps one identity across
split/population/root shifts. There are no mutable refs: an identity id
is the content pin itself, and alias observations (split/population/root)
are non-authoritative records that must resolve to at most one identity.

Membership ownership: the whole-composition pin alone cannot see a
partial overlap -- [A, B] followed by [B, C] under a new alias, or the
same images under a different grouping, would otherwise fork a second
independent history. A transactional membership index therefore records
each image SHA-256's single owning identity in the same write
transaction as identity creation. Any presented composition whose
images are already owned (fully, partially, or by several identities)
otherwise than by its exact composition pin is blocked as an ambiguous
intersection until an operator reconciles it outside the registry;
there is no merge or transfer. The index is verified against the
membership digest recorded in the registry entry chain, so truncated
or re-owned rows are detected. Identities created before membership
existed carry no digest and no rows: they are legacy-unverified, block
new identities, and are never bypassed by pin or alias -- an explicit
``backfill_membership`` under operator verification is the only way in.

Head discipline: the registry has its own append-only, hash-chained entry
log with a global monotonic sequence and head, advanced only by a
serialized compare-and-swap inside ``BEGIN IMMEDIATE`` on the catalog
connection. Mutations require the caller's expected registry receipt
(seq + head); a stale or rolled-back receipt is refused, never silently
re-based. The chain is authoritative for *every* derived table --
identities, aliases, bindings, reservations and membership are replayed
from it and compared exactly on each verification, so deleting (which
would permit a repeated genesis/reserve) or tampering with any derived
row is detected before use. If the catalog history is lost or truncated,
a surviving receipt (or a journal receipt presented to ``reconcile``)
still blocks re-genesis: an empty registry only accepts the exact
genesis receipt. There is no release/abandon for a pending reservation:
it is continued idempotently or it blocks, never dropped on a snapshot.

Local-journal binding is two-phase (reserve/commit/reconcile) against
the *contract* documented in ``docs/pod-disclosure-registry.md`` for a
future journal implementation: that journal would compute its planned
next head *before* appending, the registry reserves that exact
transition, the journal durably appends, then the registry commits.
No such journal is claimed to exist: the current
``manager.pod_disclosures`` module does not implement this contract,
and nothing here imports or depends on it. A crash inside that window
leaves a pending reservation; ``reconcile`` finishes it only when the
journal reached the planned head under the reservation's own receipt,
leaves it pending when it verifiably did not apply it, and blocks
forever on divergence -- nothing is resolved early. ``adopt_local``
is forbidden until a real, verified migrator exists; digests over a
caller's own arguments prove nothing and grant no migration.
"""
import json
import os
import re
import sqlite3
from collections.abc import Iterable, Mapping
from hashlib import sha256

from .catalog import Catalog
from .pod_metrics import ExpectedFrame, digest

SCHEMA = "pod-disclosure-registry-v1"
_COMPOSITION_KIND = "pod-disclosure-composition-v1"
_ERROR = "Invalid or stale pod disclosure registry state"
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_SPLIT_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_TABLES = (
    "pod_disclosure_registry_head",
    "pod_disclosure_registry_entries",
    "pod_disclosure_registry_identities",
    "pod_disclosure_registry_aliases",
    "pod_disclosure_registry_bindings",
    "pod_disclosure_registry_reservations",
    "pod_disclosure_registry_membership",
)


class RegistryError(ValueError):
    """Generic refusal. Messages carry no keys, paths or values."""

    def __init__(self, message=_ERROR):
        super().__init__(message)


def _require(ok):
    if not ok:
        raise RegistryError()


def _authorize(db, authorize_db):
    """Run an optional in-transaction authorization gate.

    Called with the Catalog connection inside the caller's transaction,
    after integrity verification and before any issuance or write. Only
    an exact ``True`` result admits; any other result, or an exception
    from the callback, closes access with the generic registry refusal
    (and the surrounding transaction rolls back unchanged). The callback
    must not commit or roll back the connection itself.
    """
    if authorize_db is None:
        return
    try:
        allowed = authorize_db(db)
    except Exception:
        raise RegistryError() from None
    _require(allowed is True)


def _pin(value):
    return type(value) is str and _PIN.fullmatch(value) is not None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _genesis_head():
    return digest({"schema": SCHEMA, "type": "registry-genesis"})


def genesis_receipt():
    """The exact receipt of a fresh, empty registry (seq 0)."""
    return {"seq": 0, "head_sha256": _genesis_head()}


def _receipt(value):
    _require(isinstance(value, Mapping) and set(value) == {"seq", "head_sha256"}
             and type(value["seq"]) is int and value["seq"] >= 0
             and _pin(value["head_sha256"]))
    return {"seq": value["seq"], "head_sha256": value["head_sha256"]}


def _split(value):
    _require(type(value) is str and _SPLIT_RE.fullmatch(value) is not None)
    return value


def _population(value):
    _require(_pin(value))
    return value


def _root_sha256(root):
    """Opaque journal-root label pin. The registry never opens this path."""
    _require(isinstance(root, (str, os.PathLike)))
    raw = os.fspath(root)
    _require(isinstance(raw, str) and bool(raw.strip()))
    text = os.path.normpath(raw)
    _require(bool(text))
    return sha256(text.encode("utf-8")).hexdigest()


def _coerce_frames(frames):
    """Validated cohort frames in caller order (composition sorts them)."""
    if isinstance(frames, Mapping):
        items = ((k, v, True) for k, v in frames.items())
    else:
        _require(not isinstance(frames, (str, bytes, bytearray))
                 and isinstance(frames, Iterable))
        items = ((item.key if isinstance(item, ExpectedFrame) else item["key"],
                  item, False) for item in frames)
    out, keys, images = [], set(), set()
    try:
        for key, value, from_mapping in items:
            if isinstance(value, ExpectedFrame):
                _require(value.key == key)
                frame = value
            else:
                _require(isinstance(value, Mapping))
                fields = {"image_sha256", "label_sha256", "group", "size"}
                if from_mapping:
                    _require(set(value) == fields)
                else:
                    _require(set(value) == fields | {"key"} and value["key"] == key)
                frame = ExpectedFrame(key=key, image_sha256=value["image_sha256"],
                                      label_sha256=value["label_sha256"],
                                      group=value["group"], size=value["size"])
            _require(frame.key not in keys and frame.image_sha256 not in images)
            keys.add(frame.key)
            images.add(frame.image_sha256)
            out.append(frame)
    except RegistryError:
        raise
    except Exception:
        raise RegistryError() from None
    _require(out)
    return out


def composition_pin(frames):
    """Stable history identity: images + overlap partition, nothing else.

    Canonical form is the sorted list of groups, each a sorted list of
    image_sha256 pins. Frame keys, group names, label pins, sizes, split,
    population and root never enter the pin.
    """
    cohort = _coerce_frames(frames)
    partition = {}
    for frame in cohort:
        partition.setdefault(frame.group, []).append(frame.image_sha256)
    groups = sorted(sorted(images) for images in partition.values())
    return digest({"schema": SCHEMA, "kind": _COMPOSITION_KIND, "groups": groups})


def _membership_digest(identity_id, images):
    """Digest of one identity's owned image set, recorded in the chain."""
    return digest({"schema": SCHEMA, "kind": "pod-disclosure-membership-v1",
                   "identity_id": identity_id, "images": sorted(images)})


def _local_state(state):
    """Normalise a journal ``head_state()`` mapping/object (see docs)."""
    if hasattr(state, "head_state") and callable(state.head_state):
        state = state.head_state()
    if not isinstance(state, Mapping):
        if hasattr(state, "local_head") and hasattr(state, "local_seq"):
            state = {k: getattr(state, k) for k in
                     ("local_head", "local_seq", "cohort_sha256",
                      "registry_seq", "registry_head_sha256") if hasattr(state, k)}
        else:
            raise RegistryError()
    allowed = {"local_head", "local_seq", "cohort_sha256",
               "registry_seq", "registry_head_sha256"}
    _require(set(state) <= allowed and "local_head" in state and "local_seq" in state)
    _require(_pin(state["local_head"]) and type(state["local_seq"]) is int
             and state["local_seq"] >= 0)
    out = {"local_head": state["local_head"], "local_seq": state["local_seq"],
           "cohort_sha256": state.get("cohort_sha256"),
           "registry_seq": state.get("registry_seq"),
           "registry_head_sha256": state.get("registry_head_sha256")}
    _require(out["cohort_sha256"] is None or _pin(out["cohort_sha256"]))
    _require((out["registry_seq"] is None) == (out["registry_head_sha256"] is None))
    if out["registry_seq"] is not None:
        _require(type(out["registry_seq"]) is int and out["registry_seq"] >= 0
                 and _pin(out["registry_head_sha256"]))
    return out


_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_head"
    "(id INTEGER PRIMARY KEY CHECK(id=1),seq INTEGER NOT NULL,head_sha256 TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_entries"
    "(seq INTEGER PRIMARY KEY,entry_head TEXT NOT NULL,body TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_identities"
    "(identity_id TEXT PRIMARY KEY,frames INTEGER NOT NULL,groups INTEGER NOT NULL,"
    "created_seq INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_aliases"
    "(split TEXT NOT NULL,population TEXT NOT NULL,root_sha256 TEXT NOT NULL,"
    "identity_id TEXT NOT NULL,PRIMARY KEY(split,population,root_sha256))",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_bindings"
    "(identity_id TEXT PRIMARY KEY,cohort_sha256 TEXT NOT NULL,local_head TEXT NOT NULL,"
    "local_seq INTEGER NOT NULL,adopted INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_reservations"
    "(reservation_id TEXT PRIMARY KEY,identity_id TEXT NOT NULL,status TEXT NOT NULL,"
    "cohort_sha256 TEXT NOT NULL,local_before TEXT NOT NULL,local_after TEXT NOT NULL,"
    "seq_before INTEGER NOT NULL,seq_after INTEGER NOT NULL,split TEXT NOT NULL,"
    "population TEXT NOT NULL,root_sha256 TEXT NOT NULL,created_seq INTEGER NOT NULL,"
    "resolved_seq INTEGER)",
    "CREATE INDEX IF NOT EXISTS pod_disclosure_registry_alias_identity"
    " ON pod_disclosure_registry_aliases(identity_id)",
    "CREATE INDEX IF NOT EXISTS pod_disclosure_registry_reservation_identity"
    " ON pod_disclosure_registry_reservations(identity_id,status)",
    "CREATE TABLE IF NOT EXISTS pod_disclosure_registry_membership"
    "(image_sha256 TEXT PRIMARY KEY,identity_id TEXT NOT NULL,created_seq INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS pod_disclosure_registry_membership_identity"
    " ON pod_disclosure_registry_membership(identity_id)",
)


class PodDisclosureRegistry:
    """Operator registry bound to one ``Catalog`` database (never a path)."""

    def __init__(self, catalog, *, before_verify=None):
        _require(isinstance(catalog, Catalog))
        self._catalog = catalog
        with self._catalog.open(True) as db:
            self._ensure(db, before_verify)

    # -- schema / verified head -------------------------------------------
    def _ensure(self, db, before_verify=None):
        for sql in _SCHEMA_SQL:
            db.execute(sql)
        if before_verify is not None:
            # Constructor-only admission in the same write snapshot as replay.
            before_verify(db)
            _require(db.in_transaction)
        row = db.execute(
            "SELECT seq,head_sha256 FROM pod_disclosure_registry_head WHERE id=1"
        ).fetchone()
        if row is None:
            for table in _TABLES[1:]:
                _require(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None)
            db.execute("INSERT INTO pod_disclosure_registry_head VALUES(1,0,?)",
                       (_genesis_head(),))
            return genesis_receipt()
        return self._verified(db, row)

    def _verified(self, db, row=None):
        try:
            return self._verified_inner(db, row)
        except sqlite3.Error:
            raise RegistryError() from None

    def _verified_inner(self, db, row=None):
        if row is None:
            row = db.execute(
                "SELECT seq,head_sha256 FROM pod_disclosure_registry_head WHERE id=1"
            ).fetchone()
        _require(row is not None)
        seq, head = row[0], row[1]
        _require(type(seq) is int and seq >= 0 and _pin(head))
        previous = _genesis_head()
        count = 0
        cores = []
        for entry_seq, entry_head, body in db.execute(
                "SELECT seq,entry_head,body FROM pod_disclosure_registry_entries"
                " ORDER BY seq"):
            count += 1
            _require(entry_seq == count and _pin(entry_head))
            try:
                core = json.loads(body)
            except Exception:
                raise RegistryError() from None
            _require(isinstance(core, dict) and core.get("seq") == entry_seq
                     and core.get("prev_head") == previous
                     and digest(core) == entry_head)
            cores.append(core)
            previous = entry_head
        _require(count == seq and previous == head)
        if seq == 0:
            _require(head == _genesis_head())
        self._verify_derived(db, cores)
        return {"seq": seq, "head_sha256": head}

    def _verify_derived(self, db, cores):
        """Every derived table must equal the state the chain implies.

        The entry chain is authoritative: replaying it reconstructs the
        identities, aliases, bindings and reservations tables exactly.
        A deleted or tampered row in any of them (a binding that would
        allow a repeated genesis, a reservation that would allow a
        repeated reserve, a re-owned alias) fails verification here,
        before any operation uses it. Membership is checked against
        the digest pinned at creation/backfill (see _verify_membership).
        """
        identities, aliases, bindings, reservations = {}, set(), {}, {}
        membership_pinned, membership_seqs = {}, {}
        try:
            for core in cores:
                kind, identity_id = core["kind"], core["identity_id"]
                payload, entry_seq = core["payload"], core["seq"]
                _require(isinstance(payload, dict))
                alias = (payload.get("split"), payload.get("population"),
                         payload.get("root_sha256"), identity_id)
                if kind == "identity_created":
                    _require(identity_id not in identities)
                    identities[identity_id] = (payload["frames"], payload["groups"],
                                               entry_seq)
                    aliases.add(alias)
                elif kind == "alias_observed":
                    aliases.add(alias)
                elif kind in ("local_genesis_bound", "local_adopted"):
                    _require(identity_id not in bindings)
                    bindings[identity_id] = (
                        payload["cohort_sha256"], payload["local_head"],
                        payload["local_seq"],
                        1 if kind == "local_adopted" else 0)
                    aliases.add(alias)
                elif kind == "reservation":
                    rid = payload["reservation_id"]
                    _require(rid not in reservations)
                    reservations[rid] = [identity_id, "pending",
                                         payload["cohort_sha256"],
                                         payload["local_before"],
                                         payload["local_after"],
                                         payload["seq_before"], payload["seq_after"],
                                         payload["split"], payload["population"],
                                         payload["root_sha256"], entry_seq, None]
                    aliases.add(alias)
                elif kind in ("commit", "reconcile_commit", "release_unapplied"):
                    # release_unapplied is historical only: no new code path
                    # emits it (a pending reservation is never dropped by
                    # snapshot), but old chains must still verify.
                    row = reservations[payload["reservation_id"]]
                    _require(row[0] == identity_id and row[1] == "pending")
                    row[1] = ("released_unapplied" if kind == "release_unapplied"
                              else "committed")
                    row[11] = entry_seq
                    if row[1] == "committed":
                        _require(identity_id in bindings)
                        bindings[identity_id] = (
                            row[2], row[4], row[6], bindings[identity_id][3])
                elif kind == "membership_backfilled":
                    pass
                else:
                    raise RegistryError()
                if (kind in ("identity_created", "membership_backfilled")
                        and _pin(payload.get("membership_sha256"))):
                    membership_pinned[identity_id] = payload["membership_sha256"]
                    membership_seqs.setdefault(identity_id, set()).add(entry_seq)
        except RegistryError:
            raise
        except Exception:
            raise RegistryError() from None
        actual_identities = {
            row[0]: (row[1], row[2], row[3]) for row in db.execute(
                "SELECT identity_id,frames,groups,created_seq"
                " FROM pod_disclosure_registry_identities")}
        _require(actual_identities == identities)
        actual_aliases = {
            (row[0], row[1], row[2], row[3]) for row in db.execute(
                "SELECT split,population,root_sha256,identity_id"
                " FROM pod_disclosure_registry_aliases")}
        _require(actual_aliases == aliases)
        actual_bindings = {
            row[0]: (row[1], row[2], row[3], row[4]) for row in db.execute(
                "SELECT identity_id,cohort_sha256,local_head,local_seq,adopted"
                " FROM pod_disclosure_registry_bindings")}
        _require(actual_bindings == bindings)
        actual_reservations = {
            row[0]: list(row[1:]) for row in db.execute(
                "SELECT reservation_id,identity_id,status,cohort_sha256,"
                "local_before,local_after,seq_before,seq_after,split,population,"
                "root_sha256,created_seq,resolved_seq"
                " FROM pod_disclosure_registry_reservations")}
        _require(actual_reservations ==
                 {rid: row for rid, row in reservations.items()})
        self._verify_membership(db, identities, membership_pinned, membership_seqs)

    def _verify_membership(self, db, identities, pinned, allowed_seqs):
        """Membership rows must reproduce the digest pinned in the chain.

        Identities without a pinned digest are recorded pre-membership
        (legacy) rows: the chain itself is intact, but membership is
        unverified and membership-dependent operations block until
        ``backfill_membership``. Orphan rows fail verification outright.
        """
        owned, created = {}, {}
        for image, identity_id, created_seq in db.execute(
                "SELECT image_sha256,identity_id,created_seq"
                " FROM pod_disclosure_registry_membership"):
            _require(_pin(image) and identity_id in identities
                     and type(created_seq) is int and created_seq >= 1)
            owned.setdefault(identity_id, []).append(image)
            created.setdefault(identity_id, set()).add(created_seq)
        for identity_id, digest_pinned in pinned.items():
            _require(identity_id in identities and _pin(digest_pinned))
            images = owned.get(identity_id, [])
            _require(len(images) == identities[identity_id][0])
            _require(_membership_digest(identity_id, images) == digest_pinned)
            _require(created.get(identity_id, set())
                     <= allowed_seqs.get(identity_id, set()))
        for identity_id, images in owned.items():
            if identity_id not in pinned:  # legacy: partial rows stay gated
                _require(len(images) <= identities[identity_id][0])

    def _advance(self, db, kind, identity_id, payload, expected):
        """Append one entry by CAS on (seq, head); the caller holds the write tx."""
        current = self._verified(db)
        _require(_receipt(expected) == current)
        core = {"schema": SCHEMA, "seq": current["seq"] + 1,
                "prev_head": current["head_sha256"], "kind": kind,
                "identity_id": identity_id, "payload": payload}
        entry_head = digest(core)
        changed = db.execute(
            "UPDATE pod_disclosure_registry_head SET seq=?,head_sha256=?"
            " WHERE id=1 AND seq=? AND head_sha256=?",
            (core["seq"], entry_head, current["seq"], current["head_sha256"]),
        ).rowcount
        _require(changed == 1)
        db.execute("INSERT INTO pod_disclosure_registry_entries VALUES(?,?,?)",
                   (core["seq"], entry_head, _canonical(core).decode("utf-8")))
        return {"seq": core["seq"], "head_sha256": entry_head}

    def head(self, *, authorize_db=None):
        """Current verified registry receipt.

        With ``authorize_db`` the authorization runs inside a write
        transaction (BEGIN IMMEDIATE) after integrity verification and
        before the receipt is issued, so the check serializes against
        concurrent writers exactly like a write. Without a callback
        this stays a plain read.
        """
        with self._catalog.open(authorize_db is not None) as db:
            receipt = self._verified(db)
            _authorize(db, authorize_db)
            return receipt

    def confirm_bound(self, identity_id, *, cohort_sha256, local_head,
                      local_seq, expected_registry_head, authorize_db=None):
        """Confirm the committed local binding exactly, without advancing.

        For the journal author's no-op path (replacing a bare local-head
        check): in one ``Catalog.open(True)`` write transaction this
        verifies the chain, runs ``authorize_db`` on that same
        transaction, requires the caller's expected receipt to be the
        exact current head, the identity's membership to be verified,
        the committed binding to match cohort/local head/seq exactly,
        and no pending reservation for the identity. Returns the exact
        current receipt ``{"seq", "head_sha256"}``; the registry is
        not advanced. Any mismatch, pending reservation, stale receipt
        or revocation (authorize not exactly ``True``) refuses.
        """
        _require(_pin(cohort_sha256) and _pin(local_head)
                 and type(local_seq) is int and local_seq >= 0)
        with self._catalog.open(True) as db:
            receipt = self._verified(db)
            _authorize(db, authorize_db)
            _require(_receipt(expected_registry_head) == receipt)
            self._identity_row(db, identity_id)
            self._require_membership_verified(db, identity_id)
            binding = db.execute(
                "SELECT cohort_sha256,local_head,local_seq"
                " FROM pod_disclosure_registry_bindings WHERE identity_id=?",
                (identity_id,),
            ).fetchone()
            _require(binding is not None and tuple(binding) ==
                     (cohort_sha256, local_head, local_seq))
            pending = db.execute(
                "SELECT 1 FROM pod_disclosure_registry_reservations"
                " WHERE identity_id=? AND status='pending'",
                (identity_id,),
            ).fetchone()
            _require(pending is None)
            return receipt

    # -- lookups ------------------------------------------------------------
    def _identity_row(self, db, identity_id):
        _require(_pin(identity_id))
        row = db.execute(
            "SELECT identity_id,frames,groups,created_seq"
            " FROM pod_disclosure_registry_identities WHERE identity_id=?",
            (identity_id,),
        ).fetchone()
        _require(row is not None)
        return row

    def _alias_identity(self, db, split, population, root_sha):
        row = db.execute(
            "SELECT identity_id FROM pod_disclosure_registry_aliases"
            " WHERE split=? AND population=? AND root_sha256=?",
            (split, population, root_sha),
        ).fetchone()
        return None if row is None else row[0]

    def _record_alias(self, db, identity_id, split, population, root_sha):
        """Insert an alias observation; an alias tuple owns one identity only."""
        owner = self._alias_identity(db, split, population, root_sha)
        _require(owner is None or owner == identity_id)
        if owner is None:
            db.execute("INSERT INTO pod_disclosure_registry_aliases VALUES(?,?,?,?)",
                       (split, population, root_sha, identity_id))
            return True
        return False

    def _membership_expected(self, db):
        """identity_id -> membership digest pinned by its creation/backfill entry."""
        expected = {}
        for (body,) in db.execute(
                "SELECT body FROM pod_disclosure_registry_entries ORDER BY seq"):
            try:
                core = json.loads(body)
            except Exception:
                raise RegistryError() from None
            payload = core.get("payload") or {}
            if (core.get("kind") in ("identity_created", "membership_backfilled")
                    and _pin(payload.get("membership_sha256"))):
                expected[core.get("identity_id")] = payload["membership_sha256"]
        return expected

    def _legacy_identities(self, db, expected):
        known = {row[0] for row in db.execute(
            "SELECT identity_id FROM pod_disclosure_registry_identities")}
        return known - set(expected)

    def _owners(self, db, images):
        owners = {}
        for image in images:
            row = db.execute(
                "SELECT identity_id FROM pod_disclosure_registry_membership"
                " WHERE image_sha256=?", (image,)).fetchone()
            owners[image] = None if row is None else row[0]
        return owners

    def _require_membership_verified(self, db, identity_id, expected=None):
        if expected is None:
            expected = self._membership_expected(db)
        _require(expected.get(identity_id) is not None)
        row = self._identity_row(db, identity_id)
        count = db.execute(
            "SELECT COUNT(*) FROM pod_disclosure_registry_membership"
            " WHERE identity_id=?", (identity_id,)).fetchone()[0]
        _require(count == row[1])

    def identity_for(self, *, split, population, root):
        """Resolve one (split, population, root) alias to its single identity."""
        with self._catalog.open() as db:
            self._verified(db)
            owner = self._alias_identity(db, _split(split), _population(population),
                                         _root_sha256(root))
            _require(owner is not None)
            return owner

    def status(self, identity_id):
        """Read-only verified snapshot: binding, pending reservation, head."""
        with self._catalog.open() as db:
            receipt = self._verified(db)
            self._identity_row(db, identity_id)
            binding = db.execute(
                "SELECT cohort_sha256,local_head,local_seq,adopted"
                " FROM pod_disclosure_registry_bindings WHERE identity_id=?",
                (identity_id,),
            ).fetchone()
            pending = db.execute(
                "SELECT reservation_id,local_before,local_after,seq_before,"
                "seq_after,created_seq"
                " FROM pod_disclosure_registry_reservations"
                " WHERE identity_id=? AND status='pending'",
                (identity_id,),
            ).fetchone()
            expected = self._membership_expected(db)
            owned_count = db.execute(
                "SELECT COUNT(*) FROM pod_disclosure_registry_membership"
                " WHERE identity_id=?", (identity_id,)).fetchone()[0]
            return {
                "schema": SCHEMA, "status": "research_only", "eligible": False,
                "audience": "operator", "identity_id": identity_id,
                "registry_head": receipt,
                "membership": {
                    "images": owned_count,
                    "verified": identity_id in expected,
                    "legacy": identity_id not in expected},
                "binding": None if binding is None else {
                    "cohort_sha256": binding[0], "local_head": binding[1],
                    "local_seq": binding[2], "adopted": bool(binding[3])},
                "pending": None if pending is None else {
                    "reservation_id": pending[0], "local_head_before": pending[1],
                    "local_head_after": pending[2], "local_seq_before": pending[3],
                    "local_seq_after": pending[4],
                    "reservation_receipt": self._bound_receipt(db, pending[5])},
            }

    # -- identity -----------------------------------------------------------
    def open_identity(self, frames, *, split, population, root,
                      expected_registry_head):
        """Create or reuse the one identity for this composition.

        The same images + overlap partition return the same identity under
        any split/population/root; a new alias tuple is recorded once. A
        tuple already owned by a different composition blocks. So does
        any image already owned by another identity (partial overlap or
        same images regrouped): membership ownership is decided in this
        same transaction, and ambiguous intersections block until an
        operator reconciles them outside the registry. While any legacy
        identity lacks a pinned membership digest, every open blocks --
        disjointness from its images cannot be proven, and pin/alias
        matches are never accepted as a bypass; backfill it first.
        """
        cohort = _coerce_frames(frames)
        pin = composition_pin(cohort)
        parts = len({f.group for f in cohort})
        images = sorted(f.image_sha256 for f in cohort)
        membership_sha = _membership_digest(pin, images)
        split, population, root_sha = _split(split), _population(population), _root_sha256(root)
        with self._catalog.open(True) as db:
            receipt = self._verified(db)
            _require(_receipt(expected_registry_head) == receipt)
            _require(not self._legacy_identities(db, self._membership_expected(db)))
            owners = self._owners(db, images)
            owner = self._alias_identity(db, split, population, root_sha)
            _require(owner is None or owner == pin)
            existing = db.execute(
                "SELECT 1 FROM pod_disclosure_registry_identities WHERE identity_id=?",
                (pin,)).fetchone()
            if existing is None:
                _require(all(v is None for v in owners.values()))
                # Derived rows are written only after the chain entry:
                # _advance re-verifies tables against the pre-entry chain.
                receipt = self._advance(
                    db, "identity_created", pin,
                    {"split": split, "population": population,
                     "root_sha256": root_sha, "frames": len(cohort),
                     "groups": parts, "membership_sha256": membership_sha}, receipt)
                _require(self._record_alias(db, pin, split, population, root_sha))
                db.execute("INSERT INTO pod_disclosure_registry_identities VALUES(?,?,?,?)",
                           (pin, len(cohort), parts, receipt["seq"]))
                db.executemany(
                    "INSERT INTO pod_disclosure_registry_membership VALUES(?,?,?)",
                    [(image, pin, receipt["seq"]) for image in images])
                created = True
            else:
                _require(all(v == pin for v in owners.values()))
                created = False
                if owner is None:
                    receipt = self._advance(
                        db, "alias_observed", pin,
                        {"split": split, "population": population,
                         "root_sha256": root_sha}, receipt)
                    _require(self._record_alias(db, pin, split, population, root_sha))
            return {"schema": SCHEMA, "status": "research_only", "eligible": False,
                    "audience": "operator", "identity_id": pin,
                    "composition_sha256": pin, "frames": len(cohort), "groups": parts,
                    "membership_sha256": membership_sha,
                    "created": created, "registry_head": receipt}

    def backfill_membership(self, identity_id, frames, *, expected_registry_head):
        """Operator backfill for a legacy identity created before membership.

        The presented frames must reproduce the identity pin exactly and
        match its recorded frame/group counts; no presented image may be
        owned by another identity. Missing rows are inserted and the
        membership digest is pinned by a new chain entry in the same
        transaction. Already-verified identities are an idempotent no-op.
        """
        cohort = _coerce_frames(frames)
        _require(_pin(identity_id) and composition_pin(cohort) == identity_id)
        images = sorted(f.image_sha256 for f in cohort)
        parts = len({f.group for f in cohort})
        with self._catalog.open(True) as db:
            receipt = self._verified(db)
            _require(_receipt(expected_registry_head) == receipt)
            row = self._identity_row(db, identity_id)
            _require(row[1] == len(cohort) and row[2] == parts)
            owners = self._owners(db, images)
            _require(all(v is None or v == identity_id for v in owners.values()))
            if identity_id in self._membership_expected(db):
                return {"schema": SCHEMA, "status": "research_only",
                        "eligible": False, "identity_id": identity_id,
                        "backfilled": False, "membership_verified": True,
                        "images": len(images), "registry_head": receipt}
            membership_sha = _membership_digest(identity_id, images)
            receipt = self._advance(
                db, "membership_backfilled", identity_id,
                {"membership_sha256": membership_sha, "frames": len(cohort),
                 "groups": parts}, receipt)
            # Replace (not ignore) so any partial legacy rows for this
            # identity take the backfill entry's seq, which verification
            # allows; owners were just checked to be this identity/None.
            db.executemany(
                "INSERT OR REPLACE INTO pod_disclosure_registry_membership"
                " VALUES(?,?,?)",
                [(image, identity_id, receipt["seq"]) for image in images])
            return {"schema": SCHEMA, "status": "research_only", "eligible": False,
                    "identity_id": identity_id, "backfilled": True,
                    "membership_verified": True, "membership_sha256": membership_sha,
                    "images": len(images), "registry_head": receipt}

    # -- local journal binding ------------------------------------------------
    def _bind(self, db, identity_id, *, cohort_sha256, local_head, local_seq,
              adopted, split, population, root, expected_registry_head, kind,
              extra=None):
        _require(_pin(cohort_sha256) and _pin(local_head)
                 and type(local_seq) is int and local_seq >= 0)
        split, population = _split(split), _population(population)
        root_sha = _root_sha256(root)
        self._identity_row(db, identity_id)
        self._require_membership_verified(db, identity_id)
        receipt = self._verified(db)
        _require(_receipt(expected_registry_head) == receipt)
        owner = self._alias_identity(db, split, population, root_sha)
        _require(owner is None or owner == identity_id)
        bound = db.execute(
            "SELECT cohort_sha256,local_head,local_seq,adopted"
            " FROM pod_disclosure_registry_bindings WHERE identity_id=?",
            (identity_id,),
        ).fetchone()
        if bound is not None:
            _require(tuple(bound) == (cohort_sha256, local_head, local_seq, adopted))
            return receipt, False
        clash = db.execute(
            "SELECT identity_id FROM pod_disclosure_registry_bindings"
            " WHERE cohort_sha256=? AND identity_id!=?",
            (cohort_sha256, identity_id),
        ).fetchone()
        _require(clash is None)  # one cohort detail, one history identity
        payload = {"cohort_sha256": cohort_sha256, "local_head": local_head,
                   "local_seq": local_seq, "split": split,
                   "population": population, "root_sha256": root_sha}
        payload.update(extra or {})
        receipt = self._advance(db, kind, identity_id, payload, receipt)
        self._record_alias(db, identity_id, split, population, root_sha)
        db.execute("INSERT INTO pod_disclosure_registry_bindings VALUES(?,?,?,?,?)",
                   (identity_id, cohort_sha256, local_head, local_seq, adopted))
        return receipt, True

    def bind_local(self, identity_id, *, cohort_sha256, local_head, local_seq,
                   split, population, root, expected_registry_head):
        """Bind a journal *genesis* head (local_seq 0) to an identity.

        A non-genesis local head is old, unmigrated history: refused here,
        and ``adopt_local`` stays forbidden (see its docstring) until a
        real verified migrator exists. There is no migration path today.
        """
        _require(type(local_seq) is int and local_seq == 0)
        with self._catalog.open(True) as db:
            receipt, bound = self._bind(
                db, identity_id, cohort_sha256=cohort_sha256, local_head=local_head,
                local_seq=0, adopted=0, split=split, population=population,
                root=root, expected_registry_head=expected_registry_head,
                kind="local_genesis_bound")
            return {"schema": SCHEMA, "status": "research_only", "eligible": False,
                    "identity_id": identity_id, "bound": bound,
                    "local_head": local_head, "local_seq": 0, "adopted": False,
                    "registry_head": receipt}

    def adopt_local(self, *args, **kwargs):
        """Forbidden until a real, verified migrator exists. Always refuses.

        A pre-registry local history cannot be adopted on the caller's
        say-so: no digest over caller-supplied arguments (cohort, head,
        seq, a recomputed pin) proves anything about a journal this
        registry has not read through a verified migrator. Old
        histories therefore stay blocked -- ``bind_local`` accepts only
        genesis (seq 0), and this stub accepts nothing at all. A future
        migrator must read and verify the actual journal through a
        trusted adapter before any adoption path is re-enabled here;
        historical ``local_adopted`` chain entries (if any) still
        verify, but nothing new is emitted.
        """
        raise RegistryError()

    # -- reserve / commit / release -------------------------------------------
    def _bound_receipt(self, db, created_seq):
        """A reservation's immutable receipt: chain entry head at created_seq."""
        row = db.execute(
            "SELECT entry_head FROM pod_disclosure_registry_entries WHERE seq=?",
            (created_seq,)).fetchone()
        _require(row is not None and _pin(row[0]))
        return {"seq": created_seq, "head_sha256": row[0]}

    def _reservation_row(self, db, reservation_id):
        _require(_pin(reservation_id))
        row = db.execute(
            "SELECT reservation_id,identity_id,status,cohort_sha256,local_before,"
            "local_after,seq_before,seq_after,split,population,root_sha256,"
            "created_seq"
            " FROM pod_disclosure_registry_reservations WHERE reservation_id=?",
            (reservation_id,),
        ).fetchone()
        _require(row is not None)
        return row

    def reserve(self, identity_id, *, cohort_sha256, local_head_before,
                local_head_after, local_seq_before, local_seq_after,
                split, population, root, expected_registry_head,
                authorize_db=None):
        """Reserve one planned local-journal transition (one pending each).

        Returns the pending reservation with both ``registry_head`` (the
        current head at return time) and ``reservation_receipt`` (this
        reservation's immutable bound receipt in the chain, by its
        ``created_seq``). An identical retry -- e.g. after a lost reply,
        with the then-current head as expected -- returns the same
        pending reservation, its original bound receipt recovered from
        the chain, and the current head separately; it rewrites nothing.
        ``authorize_db``, when given, runs inside this transaction after
        integrity verification and before any issuance or write --
        including on that pending-retry path; only an exact ``True``
        admits (see ``_authorize``).
        """
        _require(_pin(identity_id) and _pin(cohort_sha256) and _pin(local_head_before)
                 and _pin(local_head_after) and local_head_after != local_head_before
                 and type(local_seq_before) is int and local_seq_before >= 0
                 and type(local_seq_after) is int
                 and local_seq_after == local_seq_before + 1)
        split, population = _split(split), _population(population)
        root_sha = _root_sha256(root)
        reservation_id = digest({
            "schema": SCHEMA, "kind": "reservation", "identity_id": identity_id,
            "cohort_sha256": cohort_sha256, "local_before": local_head_before,
            "local_after": local_head_after, "seq_before": local_seq_before,
            "seq_after": local_seq_after, "split": split,
            "population": population, "root_sha256": root_sha})
        with self._catalog.open(True) as db:
            receipt = self._verified(db)
            _authorize(db, authorize_db)
            self._identity_row(db, identity_id)
            existing = db.execute(
                "SELECT status FROM pod_disclosure_registry_reservations"
                " WHERE reservation_id=?", (reservation_id,)).fetchone()
            if existing is not None:
                _require(existing[0] == "pending"
                         and _receipt(expected_registry_head) == receipt)
                return self._reservation_view(db, reservation_id, receipt, False)
            _require(_receipt(expected_registry_head) == receipt)
            self._require_membership_verified(db, identity_id)
            binding = db.execute(
                "SELECT cohort_sha256,local_head,local_seq"
                " FROM pod_disclosure_registry_bindings WHERE identity_id=?",
                (identity_id,),
            ).fetchone()
            _require(binding is not None and tuple(binding) ==
                     (cohort_sha256, local_head_before, local_seq_before))
            pending = db.execute(
                "SELECT 1 FROM pod_disclosure_registry_reservations"
                " WHERE identity_id=? AND status='pending'", (identity_id,),
            ).fetchone()
            _require(pending is None)
            owner = self._alias_identity(db, split, population, root_sha)
            _require(owner is None or owner == identity_id)
            receipt = self._advance(
                db, "reservation", identity_id,
                {"reservation_id": reservation_id, "cohort_sha256": cohort_sha256,
                 "local_before": local_head_before, "local_after": local_head_after,
                 "seq_before": local_seq_before, "seq_after": local_seq_after,
                 "split": split, "population": population,
                 "root_sha256": root_sha}, receipt)
            self._record_alias(db, identity_id, split, population, root_sha)
            db.execute(
                "INSERT INTO pod_disclosure_registry_reservations VALUES"
                "(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (reservation_id, identity_id, "pending", cohort_sha256,
                 local_head_before, local_head_after, local_seq_before,
                 local_seq_after, split, population, root_sha, receipt["seq"], None))
            return self._reservation_view(db, reservation_id, receipt, True)

    def _reservation_view(self, db, reservation_id, receipt, created):
        # registry_head is the current head at view time; reservation_receipt
        # is the reservation's own immutable bound receipt from the chain
        # (recovered by created_seq even if the reserve reply was lost and
        # the global head has since advanced through other identities).
        row = self._reservation_row(db, reservation_id)
        return {"schema": SCHEMA, "status": "research_only", "eligible": False,
                "reservation_id": row[0], "identity_id": row[1],
                "reservation_status": row[2], "cohort_sha256": row[3],
                "local_head_before": row[4], "local_head_after": row[5],
                "local_seq_before": row[6], "local_seq_after": row[7],
                "created": created, "registry_head": receipt,
                "reservation_receipt": self._bound_receipt(db, row[11])}

    def _resolve_pending(self, db, reservation_id, *, new_status, kind,
                         expected_registry_head, check, advance_from=None):
        row = self._reservation_row(db, reservation_id)
        _require(row[2] == "pending")
        self._require_membership_verified(db, row[1])
        receipt = self._verified(db)
        if advance_from is None:
            _require(_receipt(expected_registry_head) == receipt)
            advance_from = receipt
        # else: the caller (reconcile) already proved expected_registry_head
        # is this reservation's own chain-bound receipt; CAS still advances
        # from the current head.
        check(row)
        receipt = self._advance(
            db, kind, row[1],
            {"reservation_id": reservation_id, "outcome": new_status,
             "local_before": row[4], "local_after": row[5]}, advance_from)
        db.execute(
            "UPDATE pod_disclosure_registry_reservations"
            " SET status=?,resolved_seq=? WHERE reservation_id=? AND status='pending'",
            (new_status, receipt["seq"], reservation_id))
        _require(db.execute("SELECT changes()").fetchone()[0] == 1)
        if new_status == "committed":
            db.execute(
                "UPDATE pod_disclosure_registry_bindings"
                " SET local_head=?,local_seq=? WHERE identity_id=?"
                " AND cohort_sha256=? AND local_head=? AND local_seq=?",
                (row[5], row[7], row[1], row[3], row[4], row[6]))
            _require(db.execute("SELECT changes()").fetchone()[0] == 1)
        return receipt

    def commit(self, reservation_id, *, local_head_after, expected_registry_head,
               authorize_db=None):
        """Commit a pending reservation after the journal durably appended.

        The caller asserts the journal reached exactly the planned head;
        crash recovery must go through ``reconcile`` instead.
        ``authorize_db``, when given, runs inside this transaction after
        integrity verification and before any write; only an exact
        ``True`` admits (see ``_authorize``). ``reconcile`` is unchanged
        and takes no such callback.
        """
        _require(_pin(local_head_after))
        with self._catalog.open(True) as db:
            self._verified(db)
            _authorize(db, authorize_db)

            def check(row):
                _require(local_head_after == row[5])
            receipt = self._resolve_pending(
                db, reservation_id, new_status="committed", kind="commit",
                expected_registry_head=expected_registry_head, check=check)
            return self._reservation_view(db, reservation_id, receipt, False)

    # -- reconcile ------------------------------------------------------------
    # Deliberately no release/abandon operation: dropping a pending
    # reservation on a possibly stale head snapshot could discard a
    # transition the journal already applied. The same pending is instead
    # continued idempotently (reserve retry / journal re-apply under its
    # own BEGIN IMMEDIATE, then commit or reconcile); a different planned
    # transition blocks while a pending exists. Historical
    # release_unapplied entries still verify, but nothing emits them.
    def reconcile(self, identity_id, local_state, *, expected_registry_head=None):
        """Classify (and, only on full agreement, finish) crash recovery.

        ``local_state`` is the journal's ``head_state()`` result.
        The mutating outcome (``committed_by_reconcile``) additionally
        requires the exact cohort pin in the state, the state's own
        ``registry_seq``/``registry_head_sha256`` equal to *this
        reservation's* bound receipt, and an external
        ``expected_registry_head`` equal to that same bound receipt
        (the entry head at its ``created_seq``): a missing receipt, a
        foreign pin (even at a smaller seq, in either carrier), or a
        skipped seq refuses with ``blocked_receipt_mismatch`` and
        mutates nothing. Read-only classifications need no receipt.
        Statuses:
        ``consistent``; ``committed_by_reconcile``;
        ``pending_unapplied`` (journal verifiably before the planned
        transition -- the same pending is continued, never released);
        ``blocked_divergent`` / ``blocked_local_divergence`` /
        ``blocked_receipt_mismatch``; ``blocked_membership_unverified``
        (legacy identity: backfill first); ``blocked_registry_lag``
        (journal receipt ahead of this catalog);
        ``unbound_local_present`` (needs ``bind_local``; ``adopt_local``
        is forbidden, never auto-bound).
        """
        state = _local_state(local_state)
        with self._catalog.open(True) as db:
            receipt = self._verified(db)
            self._identity_row(db, identity_id)
            report = {"schema": SCHEMA, "status": "research_only",
                      "eligible": False, "audience": "operator",
                      "identity_id": identity_id, "registry_head": receipt,
                      "local_head": state["local_head"],
                      "local_seq": state["local_seq"]}
            if (state["registry_seq"] is not None
                    and (state["registry_seq"] > receipt["seq"]
                         or (state["registry_seq"] == receipt["seq"]
                             and state["registry_head_sha256"]
                             != receipt["head_sha256"]))):
                return dict(report, reconcile_status="blocked_registry_lag")
            if identity_id not in self._membership_expected(db):
                return dict(report,
                            reconcile_status="blocked_membership_unverified")
            binding = db.execute(
                "SELECT cohort_sha256,local_head,local_seq"
                " FROM pod_disclosure_registry_bindings WHERE identity_id=?",
                (identity_id,),
            ).fetchone()
            if binding is None:
                return dict(report, reconcile_status="unbound_local_present")
            if state["cohort_sha256"] != binding[0]:  # exact, incl. absent
                return dict(report, reconcile_status="blocked_divergent")
            pending = db.execute(
                "SELECT reservation_id,local_before,local_after,seq_before,"
                "seq_after,created_seq"
                " FROM pod_disclosure_registry_reservations"
                " WHERE identity_id=? AND status='pending'",
                (identity_id,),
            ).fetchone()
            local = (state["local_head"], state["local_seq"])
            if pending is not None:
                if local == (pending[2], pending[4]):
                    bound = self._bound_receipt(db, pending[5])
                    # The journal's own stored receipt must be this
                    # reservation's bound receipt: absent, foreign (even
                    # at a smaller seq) or from another reservation refuses.
                    journal_receipt = (
                        None if state["registry_seq"] is None else
                        {"seq": state["registry_seq"],
                         "head_sha256": state["registry_head_sha256"]})
                    try:
                        given = _receipt(expected_registry_head)
                    except RegistryError:
                        given = None
                    if journal_receipt != bound or given != bound:
                        return dict(report,
                                    reconcile_status="blocked_receipt_mismatch",
                                    reservation_id=pending[0])
                    new_receipt = self._resolve_pending(
                        db, pending[0], new_status="committed",
                        kind="reconcile_commit", expected_registry_head=given,
                        check=lambda row: None, advance_from=receipt)
                    return dict(report, reconcile_status="committed_by_reconcile",
                                registry_head=new_receipt,
                                reservation_id=pending[0])
                if local == (pending[1], pending[3]):
                    return dict(report, reconcile_status="pending_unapplied",
                                reservation_id=pending[0])
                return dict(report, reconcile_status="blocked_divergent",
                            reservation_id=pending[0])
            if local == (binding[1], binding[2]):
                return dict(report, reconcile_status="consistent")
            return dict(report, reconcile_status="blocked_local_divergence")


DisclosureRegistry = PodDisclosureRegistry

__all__ = [
    "SCHEMA", "DisclosureRegistry", "PodDisclosureRegistry", "RegistryError",
    "composition_pin", "genesis_receipt",
]
