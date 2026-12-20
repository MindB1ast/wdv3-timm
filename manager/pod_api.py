"""Manager-only configuration and scoped adapters, with no provider credentials."""

import hashlib
import json
import os
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .pod_client import LeasePaused, PodClient, Session, hex_id, require
from .pod_transport import SSHTransport, remaining, submit_budget, unique
from .locking import locked


@dataclass(frozen=True)
class GuardLease:
    """Local, short-lived attestation written atomically by the operator's guard."""

    path: Path
    _secret: bytes = field(default=b"", repr=False)
    _pid: int = 0

    def exclusive(self):
        return GuardLease(self.path, secrets.token_bytes(32), os.getpid())

    @property
    def owner(self):
        return hashlib.sha256(self._secret).hexdigest() if self._secret else None

    def _marker(self, session):
        require(type(session) is Session)
        return self.path.with_name(f"{self.path.name}.revoked-{session.session_id}-{session.generation}")

    def revoke(self, session):
        """Permanent for this session generation. Never wait for the operator lock."""
        try:
            self._marker(session).touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass

    def revoked(self, session):
        try:
            self._marker(session).lstat()
        except FileNotFoundError:
            return False
        return True

    def active(self, session, *, tag_input=False):
        """Only ordinary tag uploads may distinguish a reserve refusal from denial."""
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal, REASON_RESERVE

        try:
            snapshot = json.loads(self.path.read_bytes(), object_pairs_hook=unique)
            now = time.time()
            if type(snapshot) is not dict:
                return False
            if tag_input and (type(session) is not Session or session.role != "tag"
                              or self._secret or "operator" in snapshot or self.revoked(session)):
                return False
            return (snapshot.get("active") is True
                    and snapshot.get("operator") == self.owner
                    and (not self._secret or self._pid == os.getpid())
                    and type(snapshot.get("until")) is int
                    and now < snapshot["until"] <= min(session.deadline, now + 60)
                    and Session(**snapshot["session"]) == session
                    and LowRamMonitor().preflight()["ok"] is True
                    and not self.revoked(session))
        except LowRamRefusal as error:
            if tag_input and error.reason == REASON_RESERVE:
                raise
            return False
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            return False


@dataclass(frozen=True, repr=False)
class Approval:
    """Local operator material. Keep the catalog transaction through the wire call."""
    catalog: object
    campaign: object
    keys: tuple
    plans: dict
    access: object = None

    @contextmanager
    def check(self, client, ref, name, run_hint):
        from . import pod_preparation as prep
        from wdv3_server.contract import Plan

        require(ref in self.plans)
        session = client.session
        node = client.transport.node
        require(node == session.node)
        plan, grant = self.plans[ref]
        require(type(plan) is Plan and plan.protocol == session.protocol
                and plan.role == session.role and plan.session_id == session.session_id
                and plan.generation == session.generation)
        kwargs = dict(node_sha256=node, plan=plan, grant=grant)
        if plan.role == "prepare":
            require(not name)
            with self.catalog.open(write=True) as db:
                entries = prep.authorize_prepare(db, self.campaign, self.keys, **kwargs)
                require(entries)
                yield "", plan, entries
        else:
            require(plan.role == "search" and self.access.catalog is self.catalog)
            with search_access(self.access, name, write=True, surface="queue") as (db, scope, run):
                require(not run_hint or run_hint == run)
                client.check_owner(ref, name, run, plan.sha256)
                try:
                    if not client.lease.active(session):
                        raise LeasePaused
                    remaining(20)
                    environment = prep.LiveSearchEnvironment(session, client.transport)
                    entries = prep.authorize_search(db, scope, self.campaign, self.keys,
                                                    search_environment=environment, **kwargs)
                except (LeasePaused, TimeoutError):
                    raise LeasePaused(run) from None
                require(entries)
                yield run, plan, entries


def load_approval(path, catalog, access=None):
    from wdv3_server.contract import Plan
    from wdv3_server.manifest import Original
    from wdv3_server.receipts import Challenge, Preparation
    from .pod_preparation import Campaign
    from .pod_preparation_groups import Candidate, Inventory, Post, Prior

    def plan(row):
        return Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"])))

    raw = json.loads(path.read_bytes(), object_pairs_hook=unique)
    inv = raw["campaign"]["inventory"]
    inventory = Inventory(**dict(inv, posts=tuple(Post(**p) for p in inv["posts"]),
        prior=tuple(Prior(**p) for p in inv["prior"]),
        candidates=tuple(Candidate(**dict(c, original=Original(**c["original"])))
                         for c in inv["candidates"])))
    requests = tuple(Preparation(plan(s["plan"]), tuple(Original(**e) for e in s["entries"]),
                                 Challenge(**s["challenge"])) for s in raw["campaign"]["requests"])
    keys = tuple(bytes.fromhex(k) for k in raw["keys"])
    return Approval(catalog, Campaign(inventory, requests), keys,
                    {ref: (plan(p), g) for ref, (p, g) in raw["plans"].items()}, access)


@dataclass(frozen=True, repr=False)
class _ConfiguredSSH(SSHTransport):
    session: Session
    lease: GuardLease

    def _before_write(self):
        if not self.lease.active(self.session):
            raise LeasePaused

    @contextmanager
    def response(self, *args, **kwargs):
        # Also gates previously opened clients, probes and streaming archive reads.
        self._before_write()
        with super().response(*args, **kwargs) as response:
            yield response


class _ConfiguredClient(PodClient):
    def call(self, ref, action, **kwargs):
        # Serialize even the local sent=1 commit with exclusive operator takeover.
        with locked(self.directory / "pod-operator.lock"):
            if isinstance(self.lease, GuardLease) and self.lease.path.exists():
                snapshot = json.loads(self.lease.path.read_bytes(), object_pairs_hook=unique)
                if "operator" in snapshot:
                    require(snapshot.get("active") is False and action not in ("submit", "cancel"))
            return super().call(ref, action, **kwargs)


def configured_client(directory: Path, *, access=None, catalog=None):
    return _load_client(directory, access, catalog, operator=False)


def _load_client(directory, access, catalog, *, operator):
    settings = json.loads((directory / "pod-v1.json").read_bytes(), object_pairs_hook=unique)
    session = Session(**settings["session"])
    lease = GuardLease(directory / "pod-lease.json")
    offline = False
    if not operator and lease.path.exists():
        snapshot = json.loads(lease.path.read_bytes(), object_pairs_hook=unique)
        if "operator" in snapshot:
            require(snapshot.get("active") is False)
            offline = True
    # Stopped sessions need no connection material for local reads.
    transport = None
    if "ssh" in settings and not offline:
        args = dict(**settings["ssh"], identity=directory / "pod-key", known_hosts=directory / "pod-known-hosts",
                    token=(directory / "pod-token").read_text("ascii").strip())
        transport = _ConfiguredSSH(**args, session=session, lease=lease)
    approval = None
    if not offline and session.role in ("prepare", "search") and "approval" in settings:
        path = Path(settings["approval"])
        require(path.is_absolute() and not path.resolve().is_relative_to(directory.resolve()))
        approval = load_approval(path, access.catalog if access else catalog, access)
    tag_spec = None
    if session.role == "tag" and "tag_spec" in settings:
        from wdv3_server.contract import Plan
        from wdv3_server.manifest import Original
        spec = settings["tag_spec"]
        row = spec["plan"]
        tag_spec = (Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"]))),
                    tuple(Original(**e) for e in spec["entries"]))
    cls = PodClient if operator else _ConfiguredClient
    client = cls(directory / "pod-jobs.sqlite", session, lease, transport, approval=approval, tag_spec=tag_spec)
    client.directory = directory
    return client


def run_access_in_transaction(access, db, name, *, surface="queue"):
    """Resolve a pod-only grant's run/scope inside an already-open catalog tx.

    The shared core of :func:`search_access` (policy-bound run lookup,
    ``run_access(search=True)`` scope validation, split/reveal checks),
    callable on any caller-owned transaction -- no second opening, no
    BEGIN, no writes. The connection must already be in a transaction
    and bound to this access object's Catalog file, so a Catalog A
    grant can never be honored on Catalog B's connection. Returns
    ``(scope, run)``.
    """
    require(getattr(db, "in_transaction", False) is True)
    listed = [row[2] for row in db.execute("PRAGMA database_list").fetchall()
              if row[1] == "main"]
    require(len(listed) == 1 and bool(listed[0])
            and Path(listed[0]).resolve() == Path(access.catalog.file).resolve())
    require(type(name) is str and bool(name) and name in access.grants
            and access.grants[name].get("pod_only") is True)
    rows = db.execute("SELECT run FROM optimizer_api_runs WHERE grant_name=? AND policy=?",
                      (name, access._policy(name))).fetchmany(2)
    require(len(rows) == 1 and hex_id(rows[0]["run"]))
    run = rows[0]["run"]
    _, scope = access.run_access(db, name, run, surface, search=True)
    require(scope.split_id == access.grants[name]["split_id"] and not db.execute(
        "SELECT 1 FROM optimizer_split_reveals WHERE split=?", (scope.split_id,)).fetchone())
    return scope, run


def access_from_storage(catalog):
    """Fresh access config read from operator storage, with NO database writes.

    Builds an ``OptimizerAccess``-shaped object (catalog/path/config/
    operator/grants) from a fresh read of ``optimizer-access.json``,
    validating grants exactly as construction does minus worker/queue
    creation and table DDL. Suitable for pod-only
    :func:`search_access`/:func:`run_access_in_transaction` paths,
    including inside an already-open catalog transaction where a full
    ``OptimizerAccess(catalog)`` write transaction would deadlock.
    """
    from . import optimizer_data as data
    from . import optimizer_store as store
    from .optimizer_api import OptimizerAccess, _require_hash
    from .optimizer_contract import validate_versions

    path = catalog.data / "optimizer-access.json"
    require(path.is_file() and not path.is_symlink())
    config = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(config, dict) and config.get("schema_version") == 1
            and bool(config.get("grants")))
    operator = _require_hash(config["operator_token_sha256"])
    credentials = {operator}
    grants = {}
    for name, grant in config["grants"].items():
        credential = _require_hash(grant["token_sha256"])
        require(credential not in credentials and store.ID_PATTERN.fullmatch(name))
        data.AccessContext("api", grant["split_id"])
        validate_versions(grant["versions"])
        credentials.add(credential)
        grants[name] = grant
        require(type(grant.get("pod_only", False)) is bool)
        if grant.get("pod_only"):
            require("worker" not in grant and "evaluation" not in grant)
    access = object.__new__(OptimizerAccess)
    access.catalog = catalog
    access.path = path
    access.config = config
    access.operator = operator
    access.grants = grants
    access.queues = {}
    return access


@contextmanager
def search_access(access, name, *, write, surface="api"):
    require(name and access.grants[name].get("pod_only") is True)
    # BEGIN IMMEDIATE serializes submission (including lost-ACK replay) with
    # pin/reveal writes to this same catalog. Health is not an authorization.
    with access.catalog.open(write=False) as db:
        if write:
            db.execute("PRAGMA busy_timeout=0")
            db.execute("BEGIN IMMEDIATE")
        else:
            db.execute("BEGIN")
        scope, run = run_access_in_transaction(access, db, name, surface=surface)
        yield db, scope, run


def dispatch(access, name, ref, action, client):
    require(hex_id(ref) and client.session.role == "search")
    if action == "submit":
        require(client.approval is not None and client.approval.access is access)
        return client.call(ref, action, grant=name)
    with search_access(access, name, write=False) as (_, _, run):
        return client.call(ref, action, grant=name, run=run)


def pod_routes(app, access):
    from fastapi import HTTPException, Request
    from starlette.concurrency import run_in_threadpool

    @app.post("/api/optimizer/pod/{action}/{ref}")
    async def pod(request: Request, action: str, ref: str):
        with submit_budget():
            return await handle(request, action, ref)

    async def handle(request, action, ref):
        name = access._agent(request)
        if (request.query_params or request.headers.getlist("content-length") != ["2"]
                or await request.body() != b"{}"):
            raise HTTPException(403, "Pod request denied")
        try:
            def invoke():
                client = configured_client(access.catalog.data.resolve(), access=access)
                return dispatch(access, name, ref, action, client)
            return await run_in_threadpool(invoke)
        except Exception:
            # Never serialize local paths, transport errors or upstream responses.
            raise HTTPException(403, "Pod request unavailable") from None
