"""Operator only: one previously approved Rental generation, one finite series."""
import asyncio
import json
import os
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from typing import Protocol, TYPE_CHECKING

from manager import pod_api
from manager.locking import locked
from manager.pod_api import GuardLease, search_access
from manager.pod_client import PodClient, Session
from manager.pod_transport import SSHTransport, remaining
from wdv3_server.contract import Plan, authorize, digest, is_hex

from .remote_cohort_session import stopped
from .remote_rental import Blocked, Plan as QuotePlan, Rental, STOP_MARGIN, number
from .remote_rental_gpu import observation
from .pod_session_limits import (ARCHIVE_ATTEMPTS, CUDA_PAID_SCHEMA, RECOVERIES, check_cuda_series, cuda_route,
                                 exchange, portion_budget, preflight)
from .pod_session_recovery import pristine
from . import pod_session_preview as previews

if TYPE_CHECKING:
    from .pod_tenant_ssh import _Channel

_manager_worker = ContextVar("pod_manager_worker", default=None)


def check(ok, reason):
    if not ok:
        raise Blocked(reason)


@dataclass(frozen=True)
class Portion:
    session: Session
    plan: Plan
    ref: str
    grant: str = ""
    run: str = ""
    archive_bytes: int = 0
    max_polls: int = 12
    input_retries: int = 0

    @property
    def work_key(self):
        return digest([self.plan.role, self.plan.inputs, self.plan.profiles_sha256])


@dataclass(frozen=True)
class Series:
    campaign: str  # stable across generations, attempts and journal changes
    portions: tuple[Portion, ...]
    image_sha256: str
    resources_sha256: str
    install_bytes: int
    setup_download: int
    setup_s: int
    idle_s: int
    disk_bytes: int
    ram_bytes: int
    prefix: tuple[str, ...] = ()  # independently confirmed receipt hashes
    split: str = ""  # canonical legacy registry key for search
    launch_sha256: str = ""  # separately approved deployment launch manifest
    preview: previews.Preview | None = None

    def approval(self, initial):
        body = asdict(self)
        if self.preview is None:
            del body["preview"]
        return digest(dict(schema="pod-series-v1", series=body, binding=Rental._binding(initial),
                           deadline=initial["deadline"], quote=initial["quote"]))

    def validate(self, quote, end):
        check(type(self.portions) is tuple and self.portions and type(self.prefix) is tuple, "empty series")
        check(all(is_hex(x, 64) for x in (self.campaign, self.image_sha256, self.resources_sha256,
                                         *self.prefix)), "missing pin")
        for n in (self.setup_s, self.idle_s, self.disk_bytes, self.ram_bytes, self.install_bytes):
            number(n, 1)
        check(quote.stop_s >= 120 and number(self.setup_download) <= quote.download_bytes
              and self.install_bytes <= quote.upload_bytes
              and self.disk_bytes <= quote.disk_bytes and self.idle_s <= quote.work_s, "series exceeds quote")
        first = self.portions[0]
        role = first.plan.role
        check(role in ("prepare", "tag", "search") and bool(self.split) == (role == "search"), "role")
        if cuda_route(self):
            check_cuda_series(self)
        seen = set()
        sessions = set()
        check(len({p.work_key for p in self.portions}) == len(self.portions), "duplicate work")
        for i, part in enumerate(self.portions):
            number(part.max_polls, 1)
            s, p = part.session, part.plan
            check(type(s) is Session and type(p) is Plan and is_hex(part.ref)
                  and (p.role, p.session_id, p.generation) == (s.role, s.session_id, s.generation)
                  and s.role == role and s.node == first.session.node and s.deadline <= end
                  and p.split_sha256 == first.plan.split_sha256 and p.vocabulary_sha256 == first.plan.vocabulary_sha256
                  and s.session_id not in sessions and (p.inputs == first.plan.inputs if role == "search"
                                                         else seen.isdisjoint(p.inputs)), "mixed or duplicate portion")
            check((bool(part.grant) and is_hex(part.run)) if role == "search"
                  else (part.grant == part.run == ""), "scope")
            if role == "prepare":
                check(len(p.inputs) <= 128 and (i == len(self.portions)-1 or len(p.inputs) == 128), "prepare width")
            else:
                check(number(part.archive_bytes, 1) <= quote.download_bytes, "archive exceeds quote")
            if role == "tag":
                check(p.profiles_sha256 == first.plan.profiles_sha256, "tag profile changed")
            seen.update(p.inputs)
            sessions.add(s.session_id)
        check(len({part.ref for part in self.portions}) == len(self.portions), "duplicate ref")
        # Reject impossible quotes even before Manager manifests are available.
        budgets = [portion_budget(part) for part in self.portions]
        if self.preview is not None:
            check(type(self.preview) in (previews.Preview, previews.RemotePreview), "invalid preview")
            self.preview.validate(self)
            budgets.append(self.preview.traffic())
        check(self.install_bytes + sum(up for up, _ in budgets) <= quote.upload_bytes
              and self.setup_download + sum(down for _, down in budgets) <= quote.download_bytes,
              "traffic budget preflight")


class Operator(Protocol):
    """Trusted, cancellation-safe deployment and verified import, never agent callbacks."""
    def manifest(self, portion): ...
    def directory(self, portion) -> Path: ...
    async def deliver(self, series, binding, endpoint, deadline) -> dict: ...
    async def launch(self, series, binding, endpoint, deadline) -> dict: ...
    async def warm(self, runtime, deadline) -> str: ...
    async def activate(self, runtime, portion, deadline) -> tuple[str, PodClient]: ...
    async def inputs(self, client, portion, deadline) -> None: ...
    async def archive(self, client, portion, deadline) -> str: ...
    async def close(self, runtime, deadline) -> str: ...


def write(path, data, *, replace=False, publish=None):
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    if not replace:
        with path.open("xb") as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(raw)
    try:
        if publish is None:
            os.replace(out.name, path)
        else:
            publish(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)


def registry(catalog, series, *, create=True):
    role = series.portions[0].plan.role
    if role == "search":
        from .cohort_registry import root
        path = root(dict(catalog=catalog, split=series.split))
    else:
        path = catalog / ("pod-" + series.campaign)
    # Legacy init also uses exclusive mkdir; neither protocol can open the other's seal.
    seal = dict(campaign=series.campaign, role=role, split=series.portions[0].plan.split_sha256)
    if create and not path.exists():
        path.mkdir(mode=0o700)
        write(path / "pod-seal", seal)
    check(not path.is_symlink() and json.loads((path / "pod-seal").read_bytes()) == seal, "wrong registry")
    return path


def next_position(path, prefix, *, pending=False):
    check(not (path / "cuda-pending").exists(), "unresolved CUDA lifecycle")
    check(len(list(path.glob("claim-*"))) - int(pending) == len(list(path.glob("receipt-*"))) == len(prefix),
          "unresolved or stale prefix")
    completed = set()
    for i, pin in enumerate(prefix):
        receipt = json.loads((path / f"receipt-{i}").read_bytes())
        claim = json.loads((path / f"claim-{i}").read_bytes())
        check(is_hex(claim["approval"], 64), "bad approval")
        marker = json.loads((path / ("dispatch-" + digest(claim))).read_bytes())
        check(marker == dict(approval=claim["approval"]), "missing dispatch evidence")
        summary = json.loads((path / ("summary-" + claim["approval"])).read_bytes())
        if "cuda_launch" in claim:
            check(claim.get("paid_schema") == CUDA_PAID_SCHEMA, "ambiguous CUDA paid prefix")
            check(summary.get("success") is True and "stop_error" not in summary,
                  "unsuccessful CUDA series")
            closed = json.loads((path / ("cuda-close-" + claim["approval"])).read_bytes())
            check(summary.get("cuda_close") == digest(closed)
                  and closed["approval"] == claim["approval"] and closed["launch"] == claim["cuda_launch"]
                  and closed["receipts"] == summary["confirmed"], "missing CUDA close confirmation")
        check(digest(receipt) == pin and receipt["claim"] == digest(claim)
              and summary["approval"] == claim["approval"] and pin in summary["confirmed"]
              and summary["stopped"] is True and summary["billing_verified"] is True
              and claim["index"] == i and claim["previous"] == (prefix[i-1] if i else None), "changed prefix")
        keys = claim.get("paid")
        check(type(keys) is list and keys and all(is_hex(k, 64) for k in keys)
              and len(set(keys)) == len(keys) and completed.isdisjoint(keys), "unverified input history")
        completed.update(keys)
    return completed


@dataclass(frozen=True, repr=False)
class MeteredSSH(SSHTransport):
    guard: object
    owner: GuardLease
    client: PodClient
    portion: Portion
    channel: "_Channel | None" = None
    cancelled: Event = field(default_factory=Event, compare=False)
    preview: previews.Transfer | None = field(default=None, compare=False)

    def publish_lease(self, source, target):
        # Stage the bytes in the worker. Only the control loop commits, in
        # the same serial order as cancellation, revocation and active=False.
        def commit():
            check(not self.cancelled.is_set() and self.guard.lease is self.owner
                  and self.client.transport is self and self.guard.part is self.portion
                  and not self.owner.revoked(self.portion.session)
                  and self.guard.now() < min(self.guard.limit, self.portion.session.deadline),
                  "stale lease publication")
            os.replace(source, target)

        check(not self.cancelled.is_set(), "cancelled lease publication")
        self.channel.on_loop(commit)

    def _live(self, confirm=None):
        g, c, p = self.guard, self.client, self.portion
        check(g.part is p and c.transport is self and c.session == p.session
              and g.lease is c.lease is self.owner and self.owner.active(p.session)
              and g.now() < p.session.deadline, "revoked lease")
        remaining(g.left())
        check(not self.cancelled.is_set(), "cancelled transfer")
        if confirm is not None:
            confirm()  # Cancellation may arrive while waiting for the control loop.
            remaining(g.left())
            check(not self.cancelled.is_set(), "cancelled transfer")

    def _before_write(self):
        # Called after Popen. Never renew a revoked lease here or recursively
        # enter permission(): search already holds its live probe transaction.
        g, c, p = self.guard, self.client, self.portion
        check(g.lease is c.lease is self.owner and self.owner.active(p.session), "revoked lease")
        if self.preview is None:
            g.supervise()
        else:
            self.preview.check_live(self)
        check(g.part is p and c.transport is self and c.session == p.session
              and self.node == p.session.node, "changed transport")
        c.check_owner(p.ref, p.grant, p.run, p.plan.sha256)
        if p.plan.role == "tag":
            with c.permission(p.ref, p.grant, p.run) as (run, pin, _):
                check(run == p.run and pin == p.plan.sha256, "tag permission")
        else:
            a = c.approval
            plan, grant = a.plans[p.ref]
            check(plan == p.plan, "changed permission")
            authorize((plan,), grant)
            if plan.role == "search":
                access = pod_api.access_from_storage(a.catalog)
                with search_access(access, p.grant, write=False, surface="queue") as (_, scope, run):
                    check(run == p.run and scope.split_id == g.series.split, "changed search run")
            else:
                from manager.pod_preparation import authorize_prepare
                with a.catalog.open(write=False) as db:
                    db.execute("PRAGMA busy_timeout=0")
                    if not db.in_transaction:
                        db.execute("BEGIN")
                    check(authorize_prepare(db, a.campaign, a.keys, node_sha256=self.node,
                                            plan=plan, grant=grant), "prepare permission")
        self._live(self.channel._before_write if self.channel is not None else None)
        if self.preview is not None:
            self.preview.supervise(self)

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        # Charge before opening SSH, including probes, polling and failed requests.
        end = time.monotonic() + remaining(seconds)
        g = self.guard
        check(not self.cancelled.is_set(), "cancelled transfer")
        check(g.lease is self.owner and self.owner.active(g.part.session), "expired operator transport")
        if self.preview is not None:
            # Only the approved one-shot GET can spend the prepaid ceiling.
            self.preview.admit(self, method, path, headers, blocks, size)
            end = min(end, self.preview.end)
        else:
            check(not path.endswith("/report-preview"), "unapproved preview")
            g.checkpoint()
        check(not self.cancelled.is_set(), "cancelled transfer")
        if method == "PUT":
            check(any(e.cdn_md5 is None and path == "/v1/inputs/" + e.ref and e.size == size
                      and e.commitment in self.portion.plan.inputs for e in g.entries)
                  and f"X-Plan-SHA256: {self.portion.plan.sha256}\r\n" in headers, "wrong PUT")
        if self.preview is None:
            g.reserve(*exchange(size, g.part.archive_bytes if path.endswith("/archive") else 0))
        check(self.node == g.part.session.node, "changed SSH key")
        if self.preview is not None:
            self.preview.check_live(self)
        seconds = remaining(min(end - time.monotonic(), g.left(), 45))
        if self.channel is None:
            request = super().response(method, path, headers, blocks, size, seconds)
        else:
            request = self.channel.checked_response(self, method, path, headers, blocks, size,
                                                    seconds, self._live)
        with request as response:
            if self.preview is not None:
                self.preview.check_live(self)
            yield response


async def _manager_io(client, call):
    """Keep control SSH on its loop; keep each Manager transaction on one thread."""
    transport = client.transport
    if not isinstance(transport, MeteredSSH) or transport.channel is None:
        return call()

    def invoke():
        check(not transport.cancelled.is_set(), "cancelled transfer")
        _manager_worker.set(transport)  # scoped to the executor's private context
        return call()

    loop = asyncio.get_running_loop()
    worker = loop.run_in_executor(None, copy_context().run, invoke)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # A cancelled executor future does not stop a synchronous writer. Deny
        # further blocks. Drain cooperatively, but never borrow the Stop reserve
        # for a stalled pipe: Runner joins any straggler after guard teardown.
        transport.cancelled.set()
        guard = transport.guard
        worker.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        await asyncio.wait((worker,), timeout=max(0, min(.05, guard.limit - guard.now())))
        raise


async def _manager_step(fn, client, part, deadline):
    transport = client.transport
    if isinstance(transport, MeteredSSH) and transport.channel is not None:
        # ManagerOperator.inputs/archive are async adapters over synchronous
        # upload/import. Construct their coroutine only inside the worker.
        return await _manager_io(client, lambda: asyncio.run(fn(client, part, deadline)))
    return await fn(client, part, deadline)


class Window:
    def __init__(self, rental, initial, series, report, handoff=None):
        self.rental, self.initial, self.series, self.report = rental, initial, series, report
        self.handoff, self.staged = handoff, None
        self.preview_failure = None
        self.plan = QuotePlan(**initial["quote"]["plan"])
        self.start = time.monotonic()
        self.wall = time.time()
        self.end = initial["deadline"] - self.plan.stop_s - STOP_MARGIN
        self.limit = min(self.end - self.plan.export_s, initial["since"] + self.plan.prepare_s,
                         self.wall + series.setup_s)
        self.part = self.lease = None

    def now(self):
        return max(time.time(), self.wall + time.monotonic() - self.start)

    def left(self):
        left = self.limit - self.now()
        check(left > 0, "time or idle limit")
        return left

    def reserve(self, up, down):
        sent = self.report["upload"] + number(up)
        received = self.report["download"] + number(down)
        check(sent <= self.plan.upload_bytes and received <= self.plan.download_bytes, "traffic budget")
        self.report.update(upload=sent, download=received)

    def supervise(self, *, immediate=False):
        self.left()
        with (previews.immediate_supervision(self.rental) if immediate else self.rental._supervised()) as current:
            self.rental._destination_binding(current)
            check(Rental._binding(current) == Rental._binding(self.initial)
                  and all(current[k] == self.initial[k] for k in ("deadline", "quote", "since"))
                  and not self.rental._stop_reason(current, self.now()), "supervision changed")
        self.left()

    def checkpoint(self, *, issue=False):
        transport = _manager_worker.get()
        if transport is not None:
            check(transport.guard is self and not transport.cancelled.is_set()
                  and transport.owner is self.lease and not issue, "stale Manager worker")
        self.supervise()
        lease = self.lease
        if lease:
            s = self.part.session
            check(not lease.revoked(s) if issue else lease.active(s), "expired or revoked lease")
            write(lease.path, dict(active=True, operator=lease.owner, session=asdict(s),
                                   until=int(min(self.limit, s.deadline, time.time()+55))), replace=True,
                  publish=transport.publish_lease if transport is not None else None)
            check(lease.active(s), "Manager lease denied")

    async def step(self, fn, *args):
        self.checkpoint()
        async with asyncio.timeout(self.left()):
            result = await fn(*args, self.limit)
        self.checkpoint()
        return result

    async def queue(self, client, operator, directory):
        from .pod_session_manager import refresh_search

        p = self.part
        action, failures, polls = "submit", 0, 0
        retries = p.input_retries
        while True:
            self.checkpoint()
            refresh_search(client, p)
            # Only a completed call's transport timeout is retryable. If the
            # enclosing work window expires the worker may still be running.
            async with asyncio.timeout(self.left()):
                try:
                    row = await _manager_io(client, partial(client.call, p.ref, action, grant=p.grant, run=p.run))
                except (TimeoutError, ConnectionError):
                    row = dict(link="offline")
            self.left()
            if row.get("state") == "awaiting_inputs":
                self.report["paused_inputs"] = p.ref
                check(action == "submit" and row["link"] == "online" and row["ref"] == p.ref
                      and retries and not failures and not polls, "awaiting inputs: paused")
                pristine(directory, p)  # verified 412 reset sent, no remote, no uploads
                retries -= 1
                self.report.setdefault("input_retries", []).append(p.ref)
                previous = self.limit
                self.limit = min(previous, self.now() + self.series.idle_s)
                await self.step(_manager_step, operator.inputs, client, p)
                self.limit = previous
                self.report.pop("paused_inputs")
                continue
            if row["link"] == "offline":
                failures += 1
                check(failures <= RECOVERIES, "connection lost")
                if action == "submit":
                    action = "status"
            else:
                check(row["link"] in ("online", "cached") and row["ref"] == p.ref, "unconfirmed job")
                if row["state"] == "completed":
                    check(row["completed"] == row["total"] == len(p.plan.inputs), "incomplete job")
                    if action == "result":
                        check(type(row.get("result")) is dict, "missing result")
                        return row["result"]
                    action = "result"
                    continue
                check(row["state"] in ("queued", "running"), "job not recoverable")
                polls += 1
                check(polls <= p.max_polls, "poll limit")
                action = "status"
            await asyncio.sleep(min(1, self.left()))

    async def activate(self, operator, runtime, part, work_end, directory):
        previous = self.part
        self.part = part
        self.limit = min(work_end, part.session.deadline, self.now() + self.series.idle_s)
        input_limit = self.limit
        if cuda_route(self.series):
            self.report["cuda_unknown"] = "activate"
            if previous:
                self.limit = min(self.limit, previous.session.deadline)
        observed, client = await self.step(operator.activate, runtime, part)
        check(observed == runtime, "changed runtime")
        self.report.pop("cuda_unknown", None)
        self.limit = input_limit
        check(client.session == part.session and type(client.lease) is GuardLease
              and client.lease.path.resolve() == (directory / "pod-lease.json").resolve()
              and isinstance(client.transport, SSHTransport) and client.transport.node == part.session.node
              and (client.transport.host, client.transport.ssh_port, client.transport.user) == self.endpoint
              and client.transport.api_port == 8189, "unbound Manager")
        client.check_owner(part.ref, part.grant, part.run, part.plan.sha256)
        if part.plan.role == "search":
            check(client.approval.access.grants[part.grant]["split_id"] == self.series.split,
                  "wrong registry split")
        if part.plan.role == "prepare":
            position = len(self.series.prefix) + len(self.report["confirmed"])
            a = client.approval
            check(a.campaign.requests[position].plan == part.plan
                  and a.campaign.inventory.commitment == self.series.campaign, "wrong preparation position")
        return client

    async def portion(self, operator, runtime, part, work_end, path, claim, directory):
        try:
            client = await self.activate(operator, runtime, part, work_end, directory)
        except Exception:
            # Only this phase precedes both lease issuance and any submit intent.
            if not cuda_route(self.series) and pristine(directory, part) == claim["pristine"]:
                self.report["activation_failed"] = digest(claim)
            raise
        self.lease = client.lease = client.lease.exclusive()
        try:
            self.entries = operator.manifest(part).entries
            self.checkpoint(issue=True)
            client.transport = MeteredSSH(**{f.name: getattr(client.transport, f.name) for f in fields(SSHTransport)},
                                          guard=self, owner=self.lease, client=client, portion=part,
                                          channel=client.transport if self.tenant is not None else None)
            await self.step(_manager_step, operator.inputs, client, part)
            self.limit = min(work_end, part.session.deadline)
            write(path / ("dispatch-" + digest(claim)), dict(approval=claim["approval"]))
            result = await self.queue(client, operator, directory)
            self.limit = min(self.end, part.session.deadline, self.now() + self.plan.export_s)
            if part.plan.role == "prepare":
                from manager.pod_preparation import import_receipt
                self.checkpoint()
                position = claim["index"]
                a = client.approval
                envelope = client.preparation_envelope(part.ref)
                with a.catalog.open(write=True) as db:
                    import_receipt(db, a.campaign, a.keys, position, job_id=envelope["job_id"], envelope=envelope)
                self.checkpoint()
                return digest(envelope)
            # Search exposes only processed count. Archive verification reads the local envelope.
            if part.plan.role == "tag":
                check(number(result["size"], 1) <= part.archive_bytes, "oversized archive")
            for attempt in range(ARCHIVE_ATTEMPTS):
                try:
                    pin = await self.step(_manager_step, operator.archive, client, part)
                    check(is_hex(pin, 64), "missing verified import")
                    break
                except (ConnectionError, TimeoutError):
                    if attempt + 1 == ARCHIVE_ATTEMPTS:
                        raise
            # Outside the archive retry boundary, while the last lease is live.
            if part.plan.role == "search" and self.series.preview is not None and part is self.series.portions[-1]:
                transfer = None
                if type(self.series.preview) is previews.RemotePreview:
                    check(type(client.transport) is MeteredSSH and client.transport.channel is None,
                          "unsupported preview transport")
                    transfer = previews.Transfer(client, self.preview_material, pin)
                    client.transport = replace(client.transport, preview=transfer)
                self.staged = await previews.stage(self, path, transfer)
                if transfer is not None:
                    self.preview_failure = transfer.failure
            return pin
        finally:
            if isinstance(client.transport, MeteredSSH):
                client.transport.cancelled.set()
            self.lease = None
            client.transport = None
            try:
                client.lease.revoke(part.session)
            finally:
                write(client.lease.path, dict(active=False, operator=client.lease.owner), replace=True)

    async def execute(self, operator, path, endpoint):
        from .pod_session_manager import tenant_for

        self.tenant = tenant_for(operator)
        try:
            await self._execute(operator, path, endpoint)
        except BaseException as error:
            if self.tenant is not None:
                try:
                    # Invalidate and kill locally even when no work time remains.
                    async with asyncio.timeout(max(0, min(1, self.end - self.now()))):
                        await self.tenant.abort()
                except (Exception, asyncio.CancelledError):
                    error.add_note("tenant SSH cleanup unconfirmed")
            raise

    async def _execute(self, operator, path, endpoint):
        s = self.series
        check(type(endpoint) is SSHTransport and endpoint.api_port == 8189
              and endpoint.node == s.portions[0].session.node, "unapproved SSH destination")
        self.endpoint = endpoint.host, endpoint.ssh_port, endpoint.user
        self.checkpoint()
        paid, up, down = preflight(s, operator, self.plan, self.completed)
        if s.preview is not None:
            previews.authorize(s, self.handoff, operator.manifest(s.portions[-1]).entries)
            if type(s.preview) is previews.RemotePreview:
                check(self.tenant is None, "unsupported preview channel")
                self.preview_material = operator.materials[s.portions[-1].plan.sha256]
                check(self.preview_material.spec.plan == s.portions[-1].plan
                      and isinstance(self.preview_material.archive_root, Path), "preview archive binding")
            send, receive = s.preview.traffic()
            up += send
            down += receive
            check(up <= self.plan.upload_bytes and down <= self.plan.download_bytes, "preview traffic budget")
            self.reserve(send, receive)
        with observation(min(8, self.left())):
            binding = self.rental.destination(*self.endpoint)
        check(binding == dict(instance_id=self.initial["id"], session=self.initial["session"],
                              generation=self.initial["generation"], deadline=self.initial["deadline"]), "target")
        limits = self.rental.installation_limits(binding, s.install_bytes, s.setup_s)
        up += limits["reserved_before"]
        check(up <= self.plan.upload_bytes, "prior traffic reservations")
        self.report.update(preflight_upload=up, preflight_download=down)
        self.reserve(limits["reserved_before"] + s.install_bytes, s.setup_download)
        self.rental.installation_limits(binding, s.install_bytes, s.setup_s, reserve=limits)
        cuda = cuda_route(s)
        if cuda:
            self.limit = min(self.limit, s.portions[0].session.deadline)
            write(path / "cuda-pending", dict(approval=self.report["approval"], launch=s.launch_sha256))
            self.report["cuda_unknown"] = "launch"
        if s.launch_sha256:
            check(is_hex(s.launch_sha256, 64), "unapproved launch")
            proof = await self.step(operator.launch, s, binding.copy(), endpoint)
            check(proof.get("launched") is True, "attach is not deployment")
        else:
            proof = await self.step(operator.deliver, s, binding.copy(), endpoint)
        runtime = proof["runtime"]
        check(is_hex(runtime) and proof["image_sha256"] == s.image_sha256
              and proof["resources_sha256"] == s.resources_sha256 and proof["node"] == s.portions[0].session.node
              and number(proof["free_disk"]) >= s.disk_bytes and number(proof["free_ram"]) >= s.ram_bytes,
              "deployment mismatch")
        if cuda:
            self.report["cuda_unknown"] = "warm"
        check(await self.step(operator.warm, runtime) == runtime, "warmup failed")
        self.report.pop("cuda_unknown", None)
        work_end = min(self.end - self.plan.export_s, self.now() + self.plan.work_s)
        prefix = list(s.prefix)
        for part in s.portions:
            self.limit = work_end
            self.checkpoint()
            index = len(prefix)
            directory = operator.directory(part)
            with locked(directory / "pod-operator.lock"):
                lease = directory / "pod-lease.json"
                check(not lease.exists() or json.loads(lease.read_bytes()).get("active") is False, "busy Manager")
                claim = dict(index=index, previous=prefix[-1] if index else None, approval=self.report["approval"],
                              binding=binding, plan=part.plan.sha256, ref=part.ref, paid=paid[part.ref],
                              pristine=pristine(directory, part))
                if cuda:
                    claim["cuda_launch"] = s.launch_sha256
                    claim["paid_schema"] = CUDA_PAID_SCHEMA
                write(path / f"claim-{index}", claim)
                pin = await self.portion(operator, runtime, part, work_end, path, claim, directory)
            receipt = dict(claim=digest(claim), imported=pin)
            write(path / f"receipt-{index}", receipt)
            prefix.append(digest(receipt))
            self.report["confirmed"].append(prefix[-1])
            if self.preview_failure is not None:
                # Preserve the verified import, but fail closed on supervision
                # even though receive() redacts every transport exception.
                raise self.preview_failure
            self.checkpoint()
        if cuda:
            # One terminal exchange within the last export window. No retry on
            # timeout, including after a successful archive import.
            self.report["cuda_unknown"] = "close"
            check(await self.step(operator.close, runtime) == runtime, "CUDA close unconfirmed")
            closed = dict(approval=self.report["approval"], launch=s.launch_sha256, runtime=runtime,
                          receipts=list(self.report["confirmed"]))
            write(path / ("cuda-close-" + closed["approval"]), closed)
            self.report["cuda_close"] = digest(closed)
            self.report.pop("cuda_unknown")
            (path / "cuda-pending").unlink()


def run_series(rental, initial, series, *, catalog: Path, endpoint, operator: Operator, approval, handoff=None):
    """No create/start, no fallback pilot permission. Always inspect the final billing flags."""
    initial = deepcopy(initial)
    binding = Rental._binding(initial)
    check(all(binding) and is_hex(approval, 64), "missing binding or approval")
    report = dict(approval=approval, stopped=False, billing_verified=False, confirmed=[], upload=0, download=0)
    with ExitStack() as locks:
        return _guarded(rental, initial, series, catalog, endpoint, operator, report, binding, locks, handoff)


def _guarded(rental, initial, series, catalog, endpoint, operator, report, binding, locks, handoff=None):
    path = error = window = None
    claimed = False
    try:
        with rental.guard(expected=binding, series_locks=locks):
            claimed = True
            try:
                check(report["approval"] == series.approval(initial), "unapproved session")
                check((series.preview is None) == (handoff is None), "unapproved preview handoff")
                if series.preview is not None:
                    report["preview"] = dict(status="incomplete")
                window = Window(rental, initial, series, report, handoff)
                series.validate(window.plan, window.end)
                registry_path = registry(catalog, series)
                locks.enter_context(locked(registry_path / "lock"))
                path = registry_path
                window.completed = next_position(path, series.prefix)
                from .pod_session_manager import tenant_for
                if tenant_for(operator) is None:
                    asyncio.run(window.execute(operator, path, endpoint))
                else:
                    # A cancelled Manager exchange may still be unwinding.
                    # Abort on this loop, but join its executor only after Stop.
                    runner = locks.enter_context(asyncio.Runner())
                    runner.run(window.execute(operator, path, endpoint))
                window.checkpoint()
                finished = window.now()
                report.update(work_finished=finished, export_deadline=window.limit)
                check(finished < window.limit, "export deadline expired")
            except BaseException as exc:
                error = exc
                report["original_error"] = type(exc).__name__
                raise
            finally:
                if window is not None:
                    # guard.__exit__ calls finish. Its elapsed time and reconciliation
                    # share one stop reserve, independent of the last export.
                    start = report.get("work_finished") or window.now()
                    report["stop_deadline"] = min(start + window.plan.stop_s,
                                                  initial["deadline"] - STOP_MARGIN)
    except BaseException as exc:
        if exc is not error:
            report["guard_error"] = type(exc).__name__
        if error is not None and exc is not error:
            raise error from exc
        raise
    finally:
        try:
            if not claimed:
                with rental.locked() as current:
                    check(current.get("claimed") != initial["session"], "another owner")
            snapshot = initial
            if window is not None:
                left = report["stop_deadline"] - window.now()
                snapshot = dict(initial, deadline=min(report["stop_deadline"], time.time() + left))
            report.update(stopped(rental, snapshot, diagnostics=report))
        except Exception as exc:
            report["stop_error"] = type(exc).__name__
        if window is not None:
            report["stop_checked"] = window.now()
            if report["stop_checked"] >= report["stop_deadline"]:
                report["stop_error"] = "TimeoutError"
        report["success"] = (report["stopped"] and report["billing_verified"] and error is None
                             and "guard_error" not in report and "stop_error" not in report
                             and report["cost_kop"] - initial["initial_cost"] <= initial["quote"]["plan"]["budget_kop"])
        if report["success"] and window is not None and window.staged is not None:
            previews.confirm(window)
        if path:
            write(path / ("summary-" + report["approval"]), report)
        elif claimed:
            write(rental.path.with_name("pod-failure-" + digest(binding)), report)
    check(report["success"], "stop or billing unverified")
    return report
