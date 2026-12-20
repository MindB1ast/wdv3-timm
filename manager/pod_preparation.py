"""Trusted operator path. No agent routes, image decoder or local worker."""
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

from wdv3_server.contract import PROTOCOL, Plan, authorize, is_hex
from wdv3_server.journal import encode_result
from wdv3_server.manifest import LIMITS, check_manifest, schedule
from wdv3_server.receipts import Challenge, Environment, Preparation, consume, verify

from . import optimizer_data as data
from .optimizer_contract import canonical, digest, snapshot_digest
from .pod_client import require_role_transport
from .pod_preparation_groups import Inventory, check


@dataclass(frozen=True)
class Campaign:
    inventory: Inventory
    requests: tuple[Preparation, ...]

    @classmethod
    def build(cls, inventory, sessions):
        """One independently pinned (session_id, generation, Challenge) per <=128 inputs."""
        originals = tuple(c.original for c in inventory.candidates)
        chunks = [originals[start:start + 128] for start in range(0, len(originals), 128)]
        check(len(sessions) == len(chunks) and chunks)
        specs = []
        for entries, (session, generation, challenge) in zip(chunks, sessions):
            check(type(challenge) is Challenge)
            plan = Plan(PROTOCOL, session, generation, "prepare", "unassigned", None,
                        tuple(e.commitment for e in entries), schedule(entries), digest("none"),
                        LIMITS, challenge.commitment, inventory.vocabulary_sha256)
            specs.append(Preparation(plan, entries, challenge))
        return cls(inventory, tuple(specs))

    def validate(self, db):
        check(type(self.inventory) is Inventory)
        self.inventory.validate(db)
        check(type(self.requests) is tuple and self.requests)
        check(all(type(s) is Preparation and s.plan.role == "prepare" for s in self.requests))
        check(len({s.challenge.nonce for s in self.requests}) == len(self.requests))
        check(len({s.plan.session_id for s in self.requests}) == len(self.requests))
        entries = tuple(e for spec in self.requests for e in spec.entries)
        check(entries == tuple(c.original for c in self.inventory.candidates))
        check(all(len(s.entries) == 128 for s in self.requests[:-1]))
        for s in self.requests:
            check(type(s.challenge) is Challenge and type(s.plan) is Plan)
            check(s.plan.vocabulary_sha256 == self.inventory.vocabulary_sha256)
            check(s.plan.versions_sha256 == s.challenge.commitment)
            check_manifest(s.plan, s.entries)


@dataclass(frozen=True)
class Isolation:
    """Trusted operator's audited separation decision, not a wire parameter."""
    inventory_sha256: str
    prepare: tuple[Environment, ...]
    search: Environment
    isolated: bool

    @property
    def evidence_sha256(self):
        return digest(asdict(self))

    def validate(self, campaign):
        check(self.isolated is True and self.inventory_sha256 == campaign.inventory.commitment)
        check(type(self.search) is Environment and type(self.prepare) is tuple
              and len(self.prepare) == len(campaign.requests))
        for env, spec in zip(self.prepare, campaign.requests):
            check(type(env) is Environment and env.separate_from(self.search))
            check(spec.challenge.node_sha256 == env.node and spec.challenge.environment_sha256 == env.commitment)
            check(spec.challenge.isolation_sha256 == self.evidence_sha256)


def _fresh(db):
    check(db.in_transaction)
    for table in ("optimizer_splits", "optimizer_runs", "optimizer_revealed"):
        check(not db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone())


def copy_pilots(db, trusted):
    """Copy only previously verified pilot identities from a trusted operator catalog."""
    _fresh(db)
    data._registry(trusted)
    previous = dict(trusted.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
    check(all(is_hex(previous[i], 64) for i in data.REVEALED_PILOT_IMAGE_SHA256))
    data._register_pixels(db, [dict(image_sha256=i, pixel_sha256=previous[i])
                               for i in data.REVEALED_PILOT_IMAGE_SHA256])
    current = dict(db.execute("SELECT image,pixel FROM optimizer_verified_pixels"))
    check(all(current[i] == previous[i] for i in data.REVEALED_PILOT_IMAGE_SHA256))


def _pin(campaign, key_hashes):
    return dict(protocol=PROTOCOL, inventory=campaign.inventory.commitment,
                source=campaign.inventory.inventory_receipt_sha256,
                isolation=campaign.requests[0].challenge.isolation_sha256,
                plans=[s.plan.sha256 for s in campaign.requests], keys=list(key_hashes))


def audit_payload(inventory_receipt, isolation, plans, key_hashes):
    """Operator-only statement. The signing key must never be supplied to a pod."""
    return canonical(dict(schema="pod-operator-audit-v1", inventory=inventory_receipt,
                          isolation=asdict(isolation), plans=list(plans), keys=list(key_hashes))).encode()


def provision(db, campaign, *, inventory_sha256, grants, key_hashes, inventory_receipt,
              isolation, operator_key, audit_mac):
    """Before any transfer. Caller controls an independent operator-only catalog."""
    _fresh(db)
    check(type(campaign) is Campaign)
    campaign.validate(db)
    check(inventory_sha256 == campaign.inventory.commitment)
    check(type(isolation) is Isolation)
    isolation.validate(campaign)
    check(digest(inventory_receipt) == campaign.inventory.inventory_receipt_sha256)
    check(type(operator_key) is bytes and len(operator_key) == 32 and is_hex(audit_mac, 64))
    check(sha256(operator_key).hexdigest() not in key_hashes)
    payload = audit_payload(inventory_receipt, isolation, [s.plan.sha256 for s in campaign.requests], key_hashes)
    check(hmac.compare_digest(audit_mac, hmac.digest(operator_key, payload, "sha256").hex()))
    check(len(grants) == len(campaign.requests) == len(key_hashes) == len(set(key_hashes)))
    check(all(is_hex(h, 64) for h in key_hashes))
    for spec, grant in zip(campaign.requests, grants):
        authorize((spec.plan,), grant)
    # One independent catalog per campaign; never replace the trust anchor.
    db.execute("""CREATE TABLE pod_preparation_pin (
        id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL, audit_digest TEXT NOT NULL,
        audit_mac TEXT NOT NULL, signer TEXT NOT NULL)""")
    db.execute("INSERT INTO pod_preparation_pin VALUES (1,?,?,?,?)", (
        canonical(_pin(campaign, key_hashes)), sha256(payload).hexdigest(),
        audit_mac, sha256(operator_key).hexdigest()))
    db.execute("""CREATE TABLE pod_preparation_batches (
        position INTEGER PRIMARY KEY, job TEXT NOT NULL UNIQUE, receipt TEXT NOT NULL)""")
    db.execute("CREATE TABLE pod_preparation_seal (split TEXT PRIMARY KEY, body TEXT NOT NULL)")
    for table in ("pod_preparation_pin", "pod_preparation_batches", "pod_preparation_seal"):
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER {table}_{action} BEFORE {action} ON {table}
                       BEGIN SELECT RAISE(ABORT,'immutable pod evidence'); END""")
    db.execute("""CREATE TRIGGER pin_no_replace BEFORE INSERT ON pod_preparation_pin
                  BEGIN SELECT RAISE(ABORT,'immutable pod pin'); END""")


def _checked_pin(db, campaign, keys):
    check(db.in_transaction and type(campaign) is Campaign and type(keys) is tuple and len(keys) == len(campaign.requests))
    campaign.validate(db)
    check(all(type(k) is bytes and len(k) == 32 for k in keys))
    pin = _pin(campaign, [sha256(k).hexdigest() for k in keys])
    row = db.execute("SELECT body FROM pod_preparation_pin WHERE id=1").fetchone()
    check(row and secrets.compare_digest(row[0], canonical(pin)))
    return pin


def authorize_prepare(db, campaign, keys, *, node_sha256, plan, grant):
    """Check inside the operator's transaction immediately before each PUT and POST."""
    _fresh(db)
    _checked_pin(db, campaign, keys)
    check(type(plan) is Plan and plan.role == "prepare")
    authorize((plan,), grant)
    selected = [(i, s) for i, s in enumerate(campaign.requests) if s.plan == plan]
    check(len(selected) == 1)
    position, spec = selected[0]
    check(spec.challenge.node_sha256 == node_sha256)
    check(not db.execute("SELECT 1 FROM pod_preparation_batches WHERE position=?", (position,)).fetchone())
    return spec.entries


def import_receipt(db, campaign, keys, position, *, job_id, envelope):
    """Import one result in the caller's write transaction before it can enter planning."""
    _fresh(db)
    _checked_pin(db, campaign, keys)
    check(type(position) is int and 0 <= position < len(campaign.requests))
    spec = campaign.requests[position]
    check(type(envelope) is dict and set(envelope) == {"job_id", "plan_sha256", "result"})
    check(is_hex(job_id) and envelope["job_id"] == job_id and envelope["plan_sha256"] == spec.plan.sha256)
    receipt = envelope["result"]
    encode_result(job_id, spec.plan.sha256, receipt)
    db.execute("SAVEPOINT accept_pod_batch")
    try:
        consume(db, spec, receipt, keys[position])
        db.execute("INSERT INTO pod_preparation_batches VALUES (?,?,?)", (position, job_id, canonical(receipt)))
    except Exception:
        db.execute("ROLLBACK TO accept_pod_batch")
        raise
    finally:
        db.execute("RELEASE accept_pod_batch")


def _evidence(db):
    rows = db.execute("SELECT position,job,receipt FROM pod_preparation_batches ORDER BY position").fetchall()
    check(rows)
    consumed = {plan: (nonce, value) for plan, nonce, value in db.execute(
        "SELECT plan_sha256,nonce,receipt_sha256 FROM pod_prepare_consumed")}
    receipts = []
    for i, (position, job, raw) in enumerate(rows):
        receipt = json.loads(raw)
        check(i == position and consumed.get(receipt["plan_sha256"]) == (receipt["nonce"], digest(receipt)))
        receipts.append((job, receipt))
    check(len(receipts) == len(consumed))
    return receipts


def _verified(db, campaign, keys):
    pin = _checked_pin(db, campaign, keys)
    receipts = _evidence(db)
    check(len(receipts) == len(campaign.requests))
    facts = {}
    for spec, key, (_, receipt) in zip(campaign.requests, keys, receipts):
        checked = verify(spec, receipt, key)
        for frame in checked["frames"]:
            facts[frame["ref"]] = frame
    source, reasons = campaign.inventory.snapshot(facts)
    return source, reasons, dict(pin=digest(pin), receipts=digest(receipts))


def plan_split(db, campaign, keys):
    _fresh(db)
    source, reasons, _ = _verified(db, campaign, keys)
    source, assignments = data._assign_groups(db, source, 0.2, "959816")
    search = sum(len(frames) for _, part, frames in assignments if part == "search")
    closed = sum(part == "closed" for _, part, _ in assignments)
    check(all(part != "analysis" for _, part, _ in assignments))
    check(search >= 100 and closed >= 20 and closed == round(len(assignments) * 0.2))
    return source, assignments, reasons


def seal_split(db, campaign, keys, isolation: Isolation, *, expected_plan_sha256):
    check(type(isolation) is Isolation)
    isolation.validate(campaign)
    source, assignments, reasons = plan_split(db, campaign, keys)
    check(digest([source, assignments, reasons]) == expected_plan_sha256)
    evidence = dict(pin=digest(json.loads(db.execute("SELECT body FROM pod_preparation_pin").fetchone()[0])),
                    receipts=digest(_evidence(db)), isolation=isolation.evidence_sha256,
                    search_environment=asdict(isolation.search), decisions=digest(reasons))
    split = data._persist_split(db, source, assignments, "pod-compute-v1", pod_evidence=digest(evidence))
    db.execute("INSERT INTO pod_preparation_seal VALUES (?,?)", (split, canonical(evidence)))
    data.search_snapshot(db, split)
    return split


def check_seal(db, record, manifest):
    """Automatic checks on standard Manager reads; the immutable seal anchors the ledger."""
    check(digest(manifest) == record["manifest_digest"])
    row = db.execute("SELECT body FROM pod_preparation_seal WHERE split=?", (record["id"],)).fetchone()
    check(row is not None)
    evidence = json.loads(row[0])
    check(digest(evidence) == manifest["pod_preparation"])
    pin = db.execute("SELECT body FROM pod_preparation_pin WHERE id=1").fetchone()
    check(pin and digest(json.loads(pin[0])) == evidence["pin"])
    check(digest(_evidence(db)) == evidence["receipts"])
    return evidence


@dataclass(frozen=True, repr=False)
class LiveSearchEnvironment:
    """Local session and authenticated SSH transport, never a cached node report."""
    session: object
    transport: object

    def observe(self, node_sha256):
        session = self.session
        check(session.protocol == PROTOCOL and session.role == "search")
        require_role_transport(session, self.transport)
        check(session.node == node_sha256 == self.transport.node)
        nonce = secrets.token_hex(16)
        request = dict(**session.identity(), nonce=nonce)
        raw = canonical(request).encode()
        headers = f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n"
        started = time.monotonic()
        check(time.time() < session.deadline)
        # Same bounded OpenSSH direct-tcpip exchange as PUT. Keep the route
        # private to this operator check, never accept a caller-selected URL.
        reply = self.transport._exchange("POST", "/v1/environment", headers, (raw,), len(raw), 10)
        check(time.monotonic() - started <= 10 and time.time() < session.deadline)
        check(type(reply) is dict and set(reply) == {*request, "environment"})
        check(canonical({k: reply[k] for k in request}) == canonical(request))
        check(type(reply["environment"]) is dict and self.transport.node == node_sha256)
        observed = Environment(**reply["environment"])
        check(observed.node == node_sha256)
        return observed


def search_entries(db, access, campaign, keys, *, node_sha256, search_environment):
    """Operator-only, after Manager grant/run verification. Never return local metadata."""
    data._bound_run(db, access, ("queue",))
    data.assert_search_open(db, access.split_id)
    record = data._split(db, access.split_id)
    manifest = json.loads(record["body"])
    check("pod_preparation" in manifest)
    evidence = check_seal(db, record, manifest)
    check(type(search_environment) is LiveSearchEnvironment)
    pinned = Environment(**evidence["search_environment"])
    check(pinned.node == node_sha256)
    check(all(s.challenge.isolation_sha256 == evidence["isolation"] for s in campaign.requests))
    source, reasons, provenance = _verified(db, campaign, keys)
    check(all(evidence[k] == v for k, v in provenance.items()))
    check(snapshot_digest(source) == record["source_digest"] and digest(reasons) == evidence["decisions"])
    expected = {f["id"]: f for f in source["frames"]}
    originals = {f"{c.post_id}.{c.original.ext}": c.original for c in campaign.inventory.candidates}
    rows = data._eligible_frames(db, access.split_id, "search")
    check(len(rows) >= 100 and all(expected.get(f["id"]) == f for f, _ in rows))
    check(search_environment.observe(node_sha256) == pinned)
    return tuple(replace(originals[f["id"]], ref=ref) for f, ref in rows)


def authorize_search(db, access, campaign, keys, *, node_sha256, plan, grant, search_environment):
    """Only an exact, pinned search manifest may leave this catalog."""
    check(plan.role == "search" and plan.vocabulary_sha256 == campaign.inventory.vocabulary_sha256)
    check(type(search_environment) is LiveSearchEnvironment)
    check((plan.session_id, plan.generation) ==
          (search_environment.session.session_id, search_environment.session.generation))
    authorize((plan,), grant)
    entries = search_entries(db, access, campaign, keys, node_sha256=node_sha256,
                             search_environment=search_environment)
    check(plan.split_sha256 == data._split(db, access.split_id)["manifest_digest"])
    check_manifest(plan, entries)
    return entries
