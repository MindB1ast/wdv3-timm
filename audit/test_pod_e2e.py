"""4.0 isolated end-to-end: agent -> Manager -> OpenSSH direct-tcpip -> WDV3 Server.

Real components (not replaced): the Dot agent adapter
``dot_bridge.pod.pod_request`` (the function Dot's ``pod_job`` MCP tool
delegates to) over real loopback HTTP to the Manager app, Manager pod
dispatch (``load_approval`` / ``authorize_search`` run for real),
``PodClient`` ledger, production ``SSHTransport`` spawning the real
``ssh`` binary with ``-W`` direct-tcpip, and the real WDV3 Server ASGI
app + journal. Fixture wrappers observe configured_client/dispatch failures
and re-raise unchanged. Socket guards enforce loopback-only addressing.

One session carries exactly one full search plan: ``contract.authorize``
forbids two plans with overlapping inputs in a session and
``authorize_search`` requires the plan to cover the full eligible search
composition.  Cancellation therefore lives in its own test with its own
fixture session/ledger/journal (fresh temp root per test), never in a
second same-session plan.

Timing: production limits are untouched (lease attestation window,
per-exchange budgets).  The fixture re-confirms its lease file before
every agent phase (atomic rewrite, ``until`` always inside the
production window) and the gated executor waits in slices against the
same refreshed common deadline instead of one fixed timeout.

Explicitly marked fixtures / imitations:

* SSH *server* endpoint: a test-local AsyncSSH library server on loopback
  (real SSH protocol, ephemeral port, generated keys).  It is not OpenSSH
  sshd and is never contacted outside loopback; the SSH *client* is the
  real OpenSSH binary invoked by production transport code.
* Executor: ``wdv3_server.simulation`` (synthetic metadata, no models),
  wrapped only to gate progress on a test event.
* ACK loss: the loopback HTTP wire fixture drops the first successful
  ``POST /v1/jobs`` response *after* the ASGI app committed it, simulating
  a lost acknowledgement at the destination.
* Stop: local ASGI server shutdown plus removal of lease/token and the
  ssh section of settings -- an imitation of provider Stop; no provider
  or external address is contacted.
* Plan construction (operator setup only): selected search entries are
  derived from the sealed split's eligible frames.  Dispatch re-runs the
  real ``authorize_search`` (seal, receipts, live environment observe over
  SSH, ``check_manifest``), so a wrong derivation fails honestly there.
* ``environment_probe``: server-side callable supplied to
  ``create_app``; it only answers the identity-bound
  ``POST /v1/environment`` challenge with the pinned fixture environment.
  It grants nothing by itself -- Manager ``LiveSearchEnvironment``
  cross-checks the canonical identity echo and node equality against the
  session/transport, and ``authorize_search`` compares the observed
  environment with the sealed pin.  Probe values here are fixture facts
  (pin line, api port, synthetic boot/volume ids), not host measurement.
* Agent adapter envelope: Dot ``pod_job`` (OAuth subject/scope gate in
  ``dot_bridge.http_server``) and ``wdv3_optimizer_mcp.optimizer_pod``
  are separate adapters over the same Manager route; this scenario uses
  Dot's ``pod_request`` transport function directly.  The MCP envelope
  fixture (bridge store/verifier/JWKS) is described in
  ``docs/pod-e2e.md`` and covered by ``audit/test_pod_client_agents.py``.

Requires (skipped honestly, never faked, when absent): the 768 MiB reserve
preflight, an installed AsyncSSH, and an ``ssh`` client binary.  See
``docs/pod-e2e.md`` for the Linux setup.  Synthetic data only.
"""

import asyncio
import hashlib
import hmac
import http.client
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from functools import wraps
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit.pod_ssh_fixture import _install_identity
from dot_bridge.pod import pod_request
from manager import pod_client as client
from manager.pod_api import configured_client

HOST = "127.0.0.1"
TOKEN = "fixture-" + "x" * 40
SESSION_ID = "a" * 32
ALICE = "a" * 48
BOB = "b" * 48
OPERATOR = "o" * 48


def _sha(content):
    return hashlib.sha256(content).hexdigest()


@contextmanager
def loopback_only():
    """Test-process assertion guard: python sockets may only use loopback.

    The ``ssh`` subprocess is not affected by this patch; its destination
    is pinned to loopback by production ``SSHTransport.command`` (``-W
    127.0.0.1:<api_port>``) and by the fixture asserting HOST below.
    """

    def local(fn, index):
        def guarded(*args, **kwargs):
            address = args[index]
            if (address if index == 0 else address[0]) not in (HOST, "::1"):
                raise AssertionError("non-loopback connection")
            return fn(*args, **kwargs)
        return guarded

    with ExitStack() as stack:
        stack.enter_context(patch.object(socket, "getfqdn", return_value=HOST))
        stack.enter_context(patch.object(socket, "getaddrinfo", local(socket.getaddrinfo, 0)))
        for name in ("connect", "connect_ex", "bind"):
            stack.enter_context(patch.object(socket.socket, name, local(getattr(socket.socket, name), 1)))
        yield


class _Wire(BaseHTTPRequestHandler):
    """Loopback HTTP destination behind the SSH channel.

    Passes the real HTTP framing to the actual ASGI app.  When ``drop`` is
    set, the first successfully committed ``POST /v1/jobs`` reply is
    withheld (connection closed), i.e. the ACK is lost after the server
    committed the job.
    """

    def log_message(self, *args):
        pass

    def _handle(self):
        fixture = self.server.fixture
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        response = fixture.api.request(
            self.command, self.path, headers=dict(self.headers), content=body)
        route = {"/v1/environment": "environment", "/v1/health": "health",
                 "/v1/inputs/health": "inputs", "/v1/jobs": "jobs"}.get(self.path, "job")
        fixture.wire_status.append((route, response.status_code))
        if self.path == "/v1/jobs" and response.is_success:
            fixture.posts.append((self.headers.get("Idempotency-Key"),
                                  response.json()["job_id"]))
            if fixture.drop:
                fixture.drop = False
                self.close_connection = True
                return
        data = response.content
        self.send_response(response.status_code)
        if "content-type" in response.headers:
            self.send_header("Content-Type", response.headers["content-type"])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle


class _PodE2EFixture:
    """One isolated Manager + SSH + WDV3 Server arrangement in a temp dir."""

    def __init__(self, test):
        self.test = test
        self.root = Path(test.enterContext(TemporaryDirectory()))
        self.starts = []
        self.posts = []
        self.drop = True
        self.api = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.ssh_channels = []
        self.ssh_events = []
        self.wire_status = []
        self.manager_status = []
        self.manager_failures = []
        self._server_stack = None
        self._closed = False
        self.stopped = False
        self._gate_deadline = 0.0
        self.manager_port = None
        self._agent_server = None
        self._agent_thread = None
        self._env_backup = {name: os.environ.get(name) for name in
                            ("WDV3_MANAGER_PORT", "DOT_POD_GRANT_TOKEN")}

    def refresh_lease(self):
        """Re-confirm the fixture lease before a phase (production window).

        Atomic rewrite; ``until`` stays inside the production attestation
        window and the executor gate shares this refreshed deadline, so a
        long phase neither outlives the lease nor hits a stale fixed
        executor timeout.  Production limits themselves are unchanged.
        """
        if self.stopped:
            return
        payload = dict(active=True, session=asdict(self.session),
                       until=int(time.time()) + 55)
        tmp = self.data_dir / "pod-lease.json.tmp"
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, self.data_dir / "pod-lease.json")
        self._gate_deadline = time.monotonic() + 50

    # -- executor (marked simulation: synthetic, no models) ----------------
    def _execute(self, plan, progress, cancelled):
        self.starts.append(plan.sha256)

        def step(count):
            progress(count)
            if count == 1:
                self.started.set()
                while not self.release.is_set():
                    if time.monotonic() >= self._gate_deadline:
                        raise TimeoutError("fixture executor gate deadline")
                    self.release.wait(0.25)

        return self.simulation.execute(plan, step, cancelled)

    def reset_gate(self):
        self.started.clear()
        self.release.clear()

    # -- SSH server endpoint (marked: AsyncSSH library, loopback) ----------
    def _start_ssh_listener(self, identity):
        import asyncssh

        api_port = self.wire_port
        host_key = asyncssh.generate_private_key("ssh-ed25519")
        channels = self.ssh_channels
        events = self.ssh_events
        expected_key = identity.convert_to_public()

        class FixtureServer(asyncssh.SSHServer):
            def connection_made(self, conn):
                events.append("connected")

            def public_key_auth_supported(self):
                return True

            def validate_public_key(self, username, key):
                user_ok = username == "fixture"
                key_ok = key == expected_key
                events.append(("key-check", user_ok, key_ok))
                return user_ok and key_ok

            def auth_completed(self):
                events.append("authenticated")

            def connection_requested(self, dest_host, dest_port, orig_host, orig_port):
                if (dest_host, dest_port) != (HOST, api_port):
                    return False
                events.append("forward")
                channels.append(dest_port)
                return True

        async def listen():
            return await asyncssh.listen(
                HOST, 0, server_factory=FixtureServer,
                server_host_keys=[host_key], config=None)

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        server = asyncio.run_coroutine_threadsafe(listen(), loop).result(10)
        self._ssh_loop, self._ssh_thread, self._ssh_server = loop, thread, server
        pin = host_key.export_public_key().decode().strip()
        return server.get_port(), pin

    def _stop_ssh_listener(self):
        loop = getattr(self, "_ssh_loop", None)
        if loop is None:
            return
        loop.call_soon_threadsafe(self._ssh_server.close)
        asyncio.run_coroutine_threadsafe(self._ssh_server.wait_closed(), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        self._ssh_thread.join(5)
        loop.close()
        self._ssh_loop = None

    # -- Manager-side preparation (production functions, synthetic data) ---
    def _prepare_catalog_and_seal(self, prepare_env, search_env, key):
        from manager import optimizer_data as data
        from manager import pod_preparation as prep
        from manager.catalog import Catalog
        from manager.optimizer_contract import digest
        from manager.pod_preparation_groups import (
            Candidate, Inventory, Post, Prior, inventory_receipt)
        from wdv3_server import contract, manifest, receipts

        catalog = Catalog(self.root / "manager")
        self.data_dir = catalog.data
        entries = tuple(
            manifest.Original(f"{i:032x}", digest(i), len(str(i)), "png", 2, 1,
                              f"{i:032x}")
            for i in range(500, 625))
        pilots = sorted(data.REVEALED_PILOT_IMAGE_SHA256)
        posts = tuple(Post(i, None, f"{i:032x}") for i in range(1, 15)) + tuple(
            Post(i, None, e.cdn_md5) for i, e in enumerate(entries, 15))
        prior = tuple(Prior(p.md5, f"{100 + i:064x}", f"{200 + i:064x}",
                            p.id if i < 12 else None,
                            pilots[i] if i < len(pilots) else None)
                      for i, p in enumerate(posts[:14]))
        candidates = tuple(Candidate(i, e, digest(["label", i]))
                           for i, e in enumerate(entries, 15))
        receipt = inventory_receipt(posts, prior, candidates, "e" * 64)
        inventory = Inventory(posts, prior, candidates, "e" * 64, digest(receipt))
        isolation = prep.Isolation(inventory.commitment, (prepare_env,), search_env, True)
        challenge = receipts.Challenge(
            "1" * 32, prepare_env.node, "2" * 64, "3" * 64,
            isolation.evidence_sha256, prepare_env.commitment)
        campaign = prep.Campaign.build(inventory, [("b" * 32, 1, challenge)])
        spec, = campaign.requests
        grants = dict(protocol=spec.plan.protocol, session_id=spec.plan.session_id,
                      generation=1, role=spec.plan.role, plans=[spec.plan.sha256])
        hashes = (hashlib.sha256(key).hexdigest(),)
        audit = prep.audit_payload(receipt, isolation, grants["plans"], hashes)
        operator_key = b"O" * 32
        with catalog.open(True) as db:
            data._register_pixels(db, [dict(image_sha256=h,
                                            pixel_sha256=prior[i].pixel_sha256)
                                       for i, h in enumerate(pilots)])
            prep.provision(db, campaign, inventory_sha256=inventory.commitment,
                           grants=(grants,), key_hashes=hashes,
                           inventory_receipt=receipt, isolation=isolation,
                           operator_key=operator_key,
                           audit_mac=hmac.digest(operator_key, audit, "sha256").hex())

        frames = [dict(ref=e.ref, image_sha256=e.image_sha256,
                       pixel_sha256=digest(e.ref), width=2, height=1,
                       size=e.size, status="verified", format="PNG")
                  for e in entries]
        payload = dict(spec.header(), frames=frames)
        envelope = dict(job_id="1" * 32, plan_sha256=spec.plan.sha256,
                        result=dict(payload, mac=receipts.mac(key, payload)))
        with catalog.open(True) as db:
            prep.import_receipt(db, campaign, (key,), 0,
                                job_id=envelope["job_id"], envelope=envelope)
            split = prep.seal_split(
                db, campaign, (key,), isolation,
                expected_plan_sha256=digest(prep.plan_split(db, campaign, (key,))))
            seal_digest = data._split(db, split)["manifest_digest"]
            # Operator-side derivation of the plan's selected entries from
            # the sealed split.  Dispatch re-derives and verifies them for
            # real in authorize_search; a mismatch fails there, not here.
            rows = data._eligible_frames(db, split, "search")
            originals = {f"{c.post_id}.{c.original.ext}": c.original
                         for c in campaign.inventory.candidates}
            selected = tuple(replace(originals[frame["id"]], ref=ref)
                             for frame, ref in rows)
        return catalog, campaign, split, seal_digest, selected

    # -- lifecycle ------------------------------------------------------------
    def start_server(self, journal_id):
        from fastapi.testclient import TestClient
        from wdv3_server import app as server_app

        api = server_app.create_app(
            path=self.queue_path, token=TOKEN, journal_id=journal_id,
            plans=self.plans, grants=self.server_grants,
            executor=self._execute, acceptance=self.simulation.accept,
            environment_probe=lambda: self.search_env)
        stack = ExitStack()
        http = stack.enter_context(TestClient(api, base_url="http://127.0.0.1"))
        self._server_stack = stack
        self.api = http

    def stop_server(self):
        self.release.set()
        if self._server_stack is not None:
            self._server_stack.close()
            self._server_stack = None
        self.api = None

    def build(self):
        from audit.test_optimizer_store import plan as baseline_plan, versions
        from manager.api import create_app
        from manager.optimizer_api import OptimizerAccess
        from manager.optimizer_store import OptimizerStore
        from wdv3_server import contract, journal, manifest, receipts, simulation

        self.simulation = simulation
        # Loopback HTTP destination behind the SSH direct-tcpip channel.
        self.wire = self.test.enterContext(HTTPServer((HOST, 0), _Wire))
        self.wire.fixture = self
        self.wire_port = self.wire.server_port
        wire_thread = threading.Thread(
            target=self.wire.serve_forever, args=(.02,), daemon=True)
        wire_thread.start()
        self.test.addCleanup(wire_thread.join, 5)
        self.test.addCleanup(self.wire.shutdown)

        # Manager catalog dir + SSH identity material (production file layout).
        self.data_dir = (self.root / "manager").resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        import asyncssh
        identity = asyncssh.generate_private_key("ssh-ed25519")
        key_path = self.data_dir / "pod-key"
        try:
            _install_identity(key_path, identity)
        except (OSError, subprocess.SubprocessError, ValueError):
            raise AssertionError("fixture-key: local setup failed") from None
        self.ssh_port, host_pin_key = self._start_ssh_listener(identity)
        pin_line = f"[{HOST}]:{self.ssh_port} {host_pin_key}"
        (self.data_dir / "pod-known-hosts").write_text(pin_line + "\n", encoding="ascii")
        (self.data_dir / "pod-token").write_text(TOKEN, encoding="ascii")

        prepare_env = receipts.Environment(
            "fixture", "prep.invalid ssh-ed25519 AAAA", 8189, "4" * 32, "5" * 64)
        self.search_env = receipts.Environment(
            "fixture", pin_line, self.wire_port, "6" * 32, "7" * 64)
        key = b"K" * 32
        catalog, campaign, split, seal_digest, selected = (
            self._prepare_catalog_and_seal(prepare_env, self.search_env, key))
        self.catalog, self.campaign, self.split = catalog, campaign, split
        self.selected = selected
        self.test.assertGreaterEqual(len(selected), 100)

        # Optimizer access config: alice owns the pod run, bob is a second
        # real grant used only for negative rights checks.  Both pod_only.
        baseline = baseline_plan()
        profile_id = OptimizerStore(catalog).save_profile(baseline["profile"])["id"]

        def grant(token):
            return dict(split_id=split, token_sha256=_sha(token.encode()),
                        versions=versions(), pod_only=True, profile_id=profile_id,
                        **{k: baseline[k]
                           for k in ("hypothesis", "bounds", "metric", "budget")})

        config = dict(schema_version=1, operator_token_sha256=_sha(OPERATOR.encode()),
                      grants={"alice": grant(ALICE), "bob": grant(BOB)})
        (self.data_dir / "optimizer-access.json").write_text(json.dumps(config))
        access = OptimizerAccess(catalog)
        self.run_id = access.create_run("alice")
        # Bob gets his own real, active run: foreign-ref checks must fail
        # at owner verification, not merely at run lookup.
        self.bob_run_id = access.create_run("bob")

        # Exactly one full search plan in this session.  A second plan
        # with the same inputs would be rejected by contract.authorize
        # (overlapping inputs) and authorize_search requires the full
        # eligible composition anyway; cancellation is a separate test
        # with its own fresh fixture session/ledger/journal.
        self.plan = contract.Plan(
            contract.PROTOCOL, SESSION_ID, 1, "search", "search", seal_digest,
            tuple(e.commitment for e in selected), manifest.schedule(selected),
            "c" * 64, manifest.LIMITS, "d" * 64,
            campaign.inventory.vocabulary_sha256)
        self.plans = (self.plan,)
        self.server_grants = dict(protocol=contract.PROTOCOL, session_id=SESSION_ID,
                                  generation=1, role="search",
                                  plans=[self.plan.sha256])
        self.queue_path = self.root / "queue"
        self.journal_id = journal.initialize(
            self.queue_path, self.plans, self.server_grants)
        self.session = client.Session(
            contract.PROTOCOL, self.search_env.node, SESSION_ID, 1, self.journal_id,
            "search", 60, 10, int(time.time()) + 900)
        self.refresh_lease()
        self.ledger = self.data_dir / "pod-jobs.sqlite"
        self.refs = client.provision(self.ledger, self.session, [
            client.Plan(self.plan.sha256, 10, "alice", self.run_id)])
        proof = self.root / "pod-approval.json"
        auth = dict(protocol=contract.PROTOCOL, session_id=SESSION_ID, generation=1,
                    role="search", plans=[self.plan.sha256])
        proof.write_text(json.dumps(dict(
            campaign=asdict(campaign), keys=[key.hex()],
            plans={self.refs[0]: [asdict(self.plan), auth]})))
        self.settings_path = self.data_dir / "pod-v1.json"
        self.settings_path.write_text(json.dumps(dict(
            session=asdict(self.session),
            ssh=dict(host=HOST, user="fixture", ssh_port=self.ssh_port,
                     api_port=self.wire_port),
            approval=str(proof))))

        self.start_server(self.journal_id)
        # Agent layer: the real Manager app served over real loopback HTTP
        # (lifespan off, mirroring TestClient use without entering it in
        # the existing pipeline tests), reached through the Dot adapter
        # ``pod_request``.  Every pod HTTP call builds a fresh
        # configured_client from the durable files inside Manager.
        import uvicorn
        from manager import pod_api

        manager = create_app(self.data_dir)
        # AnyIO copies the request context into handle()'s worker. Share only
        # the request-local list; never retain an exception, frame or arguments.
        refusal = ContextVar("fixture_refusal", default=None)

        def observe_call(real):
            @wraps(real)
            def invoke(*args, **kwargs):
                try:
                    return real(*args, **kwargs)
                except Exception as error:
                    sites = refusal.get()
                    if sites is not None and not sites:
                        tb = error.__traceback__
                        caller = None
                        while tb.tb_next is not None:
                            caller, tb = tb, tb.tb_next
                        # A shared assertion helper alone would hide which
                        # condition failed. Keep its immediate caller too.
                        origin = tb.tb_frame.f_code.co_name
                        chain = (tb, caller) if caller and origin in ("require", "check") else (tb,)
                        for site in chain:
                            frame = site.tb_frame
                            sites.append((real.__name__, frame.f_globals.get("__name__"),
                                          frame.f_code.co_name, site.tb_lineno, type(error).__name__))
                    raise
            return invoke

        for name in ("configured_client", "dispatch"):
            self.test.enterContext(patch.object(pod_api, name, observe_call(getattr(pod_api, name))))

        async def observed(scope, receive, send):
            # Observe the actual response before Dot reduces failures to ValueError.
            # Never collect the path (contains ref), headers or response body.
            sites = []
            ssh_start = len(self.ssh_events)

            async def record(message):
                if message["type"] == "http.response.start":
                    self.manager_status.append((message["status"], "endpoint" in scope))
                    if message["status"] == 403 and len(self.ssh_events) == ssh_start and sites:
                        self.manager_failures.append(tuple(sites))
                await send(message)

            marker = refusal.set(sites)
            try:
                await manager(scope, receive, record)
            finally:
                refusal.reset(marker)

        self._agent_server = uvicorn.Server(uvicorn.Config(
            observed, host=HOST, port=0,
            lifespan="off", log_level="warning"))
        self._agent_thread = threading.Thread(
            target=self._agent_server.run, daemon=True)
        self._agent_thread.start()
        deadline = time.monotonic() + 10
        while not self._agent_server.started:
            if time.monotonic() >= deadline or not self._agent_thread.is_alive():
                raise RuntimeError("loopback Manager HTTP server did not start")
            time.sleep(0.02)
        self.manager_port = (
            self._agent_server.servers[0].sockets[0].getsockname()[1])

    def call(self, action, ref, token=ALICE):
        """One agent call through the real Dot adapter over Manager HTTP.

        The fixture is sequential: only events since this call began
        belong to this request. No diagnostic retry on a lost response.
        """
        self.refresh_lease()
        if token is None:
            os.environ.pop("DOT_POD_GRANT_TOKEN", None)
        else:
            os.environ["DOT_POD_GRANT_TOKEN"] = token
        os.environ["WDV3_MANAGER_PORT"] = str(self.manager_port)
        m, s, w = len(self.manager_status), len(self.ssh_events), len(self.wire_status)
        f = len(self.manager_failures)
        try:
            return pod_request(ref, action)
        except ValueError as exc:
            exc.add_note(f"{action}: Manager (HTTP, routed)={self.manager_status[m:]}, "
                         f"SSH={self.ssh_events[s:]}, pod HTTP={self.wire_status[w:]}")
            if len(self.manager_failures) > f:
                exc.add_note(f"Manager 403 before SSH: {self.manager_failures[f]}")
            raise

    def direct_call(self, action, ref, token=ALICE):
        """Direct loopback HTTP to the same temporary Manager.

        Negative checks only: observes the real middleware/route status
        without changing the response, because the Dot adapter collapses
        every refusal into ``ValueError`` (and without a configured grant
        token it refuses locally before any HTTP at all).  Origin is
        correct by construction; with ``token=None`` no Authorization
        header is sent at all.  Returns ``(status, payload)``.
        """
        self.refresh_lease()
        headers = {"Origin": f"http://127.0.0.1:{self.manager_port}",
                   "Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        conn = http.client.HTTPConnection(HOST, self.manager_port, timeout=25)
        try:
            conn.request("POST", f"/api/optimizer/pod/{action}/{ref}", b"{}", headers)
            response = conn.getresponse()
            raw = response.read(4096)
            status = response.status
        finally:
            conn.close()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            payload = raw.decode("utf-8", "replace")
        return status, payload

    def stop_imitation(self):
        """Marked provider-Stop imitation: local server + lease/token gone."""
        self.stopped = True
        self.stop_server()
        (self.data_dir / "pod-lease.json").unlink(missing_ok=True)
        (self.data_dir / "pod-token").unlink(missing_ok=True)
        self.settings_path.write_text(json.dumps(
            dict(session=asdict(self.session))))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.release.set()
        self.stop_server()
        if self._agent_server is not None:
            self._agent_server.should_exit = True
            self._agent_thread.join(5)
            self._agent_server = None
        for name, value in self._env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._stop_ssh_listener()


class PlanContractTests(unittest.TestCase):
    """Plan creation/authorization without AsyncSSH, SSH or the reserve.

    Pins the two contract facts the e2e fixture is built around: a single
    full-composition plan authorizes and initializes a journal, while a
    second plan reusing the same inputs in the same session is refused
    by ``contract.authorize`` -- which is why cancellation lives in its
    own test/session instead of a second plan.
    """

    def _plan(self, entries, profiles="c" * 64):
        from wdv3_server import contract, manifest

        return contract.Plan(
            contract.PROTOCOL, SESSION_ID, 1, "search", "search", "b" * 64,
            tuple(e.commitment for e in entries), manifest.schedule(entries),
            profiles, manifest.LIMITS, "d" * 64, "f" * 64)

    def _entries(self, count=3):
        from wdv3_server import manifest

        return tuple(manifest.Original(
            ref=f"{i + 1:032x}", image_sha256=_sha(str(i).encode()),
            size=len(str(i)), ext="png", width=2, height=1)
            for i in range(count))

    def test_single_full_plan_authorizes_and_initializes(self):
        from wdv3_server import contract, journal, manifest

        entries = self._entries()
        plan = self._plan(entries)
        manifest.check_manifest(plan, entries)  # full composition required
        with self.assertRaises(ValueError):
            manifest.check_manifest(plan, entries[:-1])
        grants = dict(protocol=contract.PROTOCOL, session_id=SESSION_ID,
                      generation=1, role="search", plans=[plan.sha256])
        self.assertEqual(contract.authorize((plan,), grants),
                         {plan.sha256: plan})
        with TemporaryDirectory() as temp:
            queue = Path(temp) / "queue"
            journal_id = journal.initialize(queue, (plan,), grants)
            self.assertEqual(len(journal_id), 32)
            self.assertTrue(queue.is_file())
            self.assertTrue(queue.with_name(queue.name + ".bindings").is_file())

    def test_second_plan_with_same_inputs_is_refused(self):
        from dataclasses import replace as dc_replace

        from wdv3_server import contract, journal

        entries = self._entries()
        first = self._plan(entries)
        second = dc_replace(first, profiles_sha256="e" * 64)
        self.assertNotEqual(first.sha256, second.sha256)
        grants = dict(protocol=contract.PROTOCOL, session_id=SESSION_ID,
                      generation=1, role="search",
                      plans=[first.sha256, second.sha256])
        with self.assertRaises(ValueError):
            contract.authorize((first, second), grants)
        with TemporaryDirectory() as temp:
            queue = Path(temp) / "queue"
            with self.assertRaises(ValueError):
                journal.initialize(queue, (first, second), grants)
            self.assertFalse(queue.exists())


class PodE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("asyncssh") is None or shutil.which("ssh") is None:
            raise unittest.SkipTest(
                "requires installed AsyncSSH and OpenSSH client "
                "(see docs/pod-e2e.md); skipping honestly, never faked")
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}")

    def setUp(self):
        self.enterContext(loopback_only())
        self.enterContext(patch.dict(
            os.environ, SSH_AUTH_SOCK="", SSH_ASKPASS_REQUIRE="never"))
        self.fx = _PodE2EFixture(self)
        self.addCleanup(self.fx.close)
        self.fx.build()
        self.ref1, = self.fx.refs

    def wait_state(self, ref, state, token=ALICE, timeout=20):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = self.fx.call("status", ref, token=token)
            if last["state"] == state:
                return last
            time.sleep(0.1)
        self.fail(f"job did not reach {state}: {last}")

    def test_ack_loss_recovery_and_stop_cached_result(self):
        fx = self.fx
        # ACK lost after the server committed the first submit.  Agent
        # calls go through the real Dot adapter (pod_request) over real
        # loopback HTTP to the Manager; authorization is Manager-side.
        body = fx.call("submit", self.ref1)
        self.assertEqual(body["link"], "offline")
        self.assertTrue(fx.started.wait(10), "executor never started")
        self.assertEqual(len(fx.posts), 1)
        self.assertEqual(fx.starts, [fx.plan.sha256])

        # Recovery by another client: this adapter call builds a fresh
        # configured_client+PodClient inside Manager from the durable
        # files and replays the persisted idempotency key -- one run only.
        body = fx.call("submit", self.ref1)
        self.assertEqual((body["state"], body["link"], body["completed"]),
                         ("running", "online", 1))
        self.assertEqual(len(fx.posts), 2)
        self.assertEqual(fx.posts[0], fx.posts[1])  # same key and job_id
        self.assertEqual(fx.starts, [fx.plan.sha256])
        self.assertTrue(fx.ssh_channels)
        self.assertEqual(set(fx.ssh_channels), {fx.wire_port})

        # Rights, checked at the real Manager HTTP boundary (the adapter
        # alone would collapse these to ValueError, which proves no code):
        # bob has his own active run, so his foreign-ref calls reach owner
        # verification and are refused there with an exact 403; an
        # anonymous request (no bearer header, correct Origin) is refused
        # by the protect middleware, also with an exact 403 per contract.
        # The adapter with no configured grant token refuses locally,
        # before any HTTP -- that shape is asserted separately and is not
        # used as HTTP evidence.  None of this may re-enqueue anything.
        for action in ("status", "submit"):
            status, _ = fx.direct_call(action, self.ref1, token=BOB)
            self.assertEqual(status, 403, action)
        status, _ = fx.direct_call("status", self.ref1, token=None)
        self.assertEqual(status, 403)
        with self.assertRaises(ValueError):
            fx.call("status", self.ref1, token=BOB)
        with self.assertRaises(ValueError):
            fx.call("status", self.ref1, token=None)
        self.assertEqual(len(fx.posts), 2)
        self.assertEqual(fx.starts, [fx.plan.sha256])

        # Progress while the executor is gated.
        body = fx.call("status", self.ref1)
        self.assertEqual(body["state"], "running")
        self.assertGreaterEqual(body["completed"], 1)
        self.assertEqual(body["total"], len(fx.selected))

        fx.release.set()
        self.wait_state(self.ref1, "completed")
        result = fx.call("result", self.ref1)
        self.assertEqual(result["result"], {"processed": len(fx.selected)})
        self.assertEqual(fx.starts, [fx.plan.sha256])

        # Marked Stop imitation: local server gone, no connection material
        # left in Manager settings; the cached result remains available.
        fx.stop_imitation()
        self.assertIsNone(configured_client(fx.data_dir).transport)
        cached = fx.call("result", self.ref1)
        self.assertEqual(cached["link"], "cached")
        self.assertEqual(cached["result"], {"processed": len(fx.selected)})

    def test_cancel_running_job(self):
        # Separate test, own fixture session/ledger/journal (fresh temp
        # root per test) with its single full plan -- no second plan in
        # one session, which contract.authorize forbids.
        fx = self.fx
        fx.drop = False  # this scenario keeps its ACKs
        body = fx.call("submit", self.ref1)
        self.assertEqual(body["link"], "online")
        self.assertTrue(fx.started.wait(10), "executor never started")
        self.assertEqual(fx.call("cancel", self.ref1)["state"],
                         "cancel_requested")
        fx.release.set()
        self.wait_state(self.ref1, "cancelled")
        self.assertNotIn("result", fx.call("result", self.ref1))
        self.assertEqual(fx.starts, [fx.plan.sha256])

    def test_journal_loss_blocks_replay(self):
        fx = self.fx
        body = fx.call("submit", self.ref1)
        self.assertEqual(body["link"], "offline")  # ACK dropped, job committed
        self.assertTrue(fx.started.wait(10), "executor never started")
        self.assertEqual(len(fx.posts), 1)

        # Old journal (and its witness bindings file) are lost; a fresh
        # journal/server replaces them with a new journal identity.
        fx.release.set()
        fx.stop_server()
        fx.queue_path.unlink()
        fx.queue_path.with_name(fx.queue_path.name + ".bindings").unlink()
        from wdv3_server import journal
        new_id = journal.initialize(fx.queue_path, fx.plans, fx.server_grants)
        fx.start_server(new_id)

        # Real authorize_search observes the new journal identity against
        # the session's old one via SSH and refuses before any new POST.
        # Asserted as the exact Manager HTTP 403 via a direct request
        # (the adapter would only collapse it to ValueError); posts/starts
        # unchanged below prove there was no re-enqueue/second execution.
        status, _ = fx.direct_call("submit", self.ref1)
        self.assertEqual(status, 403)
        self.assertEqual(len(fx.posts), 1)
        self.assertEqual(fx.starts, [fx.plan.sha256])
        # The ledger never learned the remote id (ACK was dropped) and the
        # replacement journal cannot be reconciled: status stays an
        # unconfirmed unknown, never a silent success or a second run.
        body = fx.call("status", self.ref1)
        self.assertEqual((body["state"], body["link"]), ("unknown", "unconfirmed"))

        # Losing the Manager ledger too: direct submit is refused with
        # the exact Manager 403 and the ledger is not silently recreated
        # by the read path.
        fx.ledger.unlink()
        status, _ = fx.direct_call("submit", self.ref1)
        self.assertEqual(status, 403)
        self.assertFalse(fx.ledger.exists())
        self.assertEqual(fx.starts, [fx.plan.sha256])


if __name__ == "__main__":
    unittest.main()
