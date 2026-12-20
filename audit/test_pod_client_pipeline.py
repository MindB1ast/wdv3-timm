"""4.0: synthetic Manager grant -> HTTP/SSH -> FastAPI -> durable simulator."""

import asyncio
import hashlib
import hmac
import importlib.util
import json
import os
import shutil
import socket
import sqlite3
import threading
import time
import unittest
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor
from audit.pod_ssh_fixture import _install_identity
from manager import pod_client as client, pod_transport
from manager.pod_api import Approval, configured_client

HOST = "127.0.0.1"
TOKEN = "fixture-" + "x" * 40


@contextmanager
def loopback_only():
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


@contextmanager
def direct_pipe(command, **kwargs):
    """Replace only OpenSSH's stdio forwarder, retaining actual HTTP framing."""
    host, port = command[command.index("-W") + 1].split(":")
    if host != HOST:
        raise AssertionError("non-loopback destination")
    with socket.create_connection((host, int(port)), timeout=5) as conn, \
            conn.makefile("wb") as writer, conn.makefile("rb") as reader:
        yield SimpleNamespace(stdin=writer, stdout=reader, kill=conn.close)


@contextmanager
def ssh_listener(directory, port):
    import asyncssh

    host_key = asyncssh.generate_private_key("ssh-ed25519")
    identity = asyncssh.generate_private_key("ssh-ed25519")
    _install_identity(directory / "pod-key", identity)
    channels = []

    class FixtureServer(asyncssh.SSHServer):
        def public_key_auth_supported(self):
            return True

        def validate_public_key(self, username, key):
            return username == "fixture" and key == identity.convert_to_public()

        def connection_requested(self, dest_host, dest_port, orig_host, orig_port):
            if (dest_host, dest_port) != (HOST, port):
                return False
            channels.append(dest_port)
            return True

    async def listen():
        return await asyncssh.listen(HOST, 0, server_factory=FixtureServer,
                                     server_host_keys=[host_key], config=None)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        server = asyncio.run_coroutine_threadsafe(listen(), loop).result(5)
        try:
            yield server.get_port(), host_key.export_public_key().decode().strip(), channels
        finally:
            loop.call_soon_threadsafe(server.close)
            asyncio.run_coroutine_threadsafe(server.wait_closed(), loop).result(5)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()


class Wire(BaseHTTPRequestHandler):
    """Pass requests to the actual ASGI app. Drop the first committed reply."""
    def log_message(self, *args):
        pass

    def do_GET(self):
        fixture = self.server.fixture
        length = int(self.headers.get("Content-Length", "0"))

        def chunks():
            remaining = length
            while remaining:
                data = self.rfile.read(min(remaining, pod_transport.CHUNK))
                if not data:
                    raise EOFError
                remaining -= len(data)
                yield data

        body = chunks() if self.command == "PUT" else self.rfile.read(length)
        if self.path == "/v1/jobs" and hasattr(fixture, "catalog"):
            # A second writer (including pin_final) must be unable to commit at POST.
            with closing(sqlite3.connect(fixture.catalog.file, timeout=0)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as error:
                    fixture.locks.append("locked" in str(error))
                else:
                    fixture.locks.append(False)
        response = fixture.api.request(self.command, self.path, headers=dict(self.headers), content=body)
        if self.path == "/v1/jobs" and response.is_success and hasattr(fixture, "posts"):
            fixture.posts.append((self.headers["Idempotency-Key"], response.json()["job_id"]))
            if fixture.drop:
                fixture.drop = False
                self.close_connection = True
                return
        data = response.content
        if self.path.endswith("/result"):
            fixture.envelope = len(data)
            data += getattr(fixture, "extra", b"")
        if self.command == "PUT":
            fixture.upload_status = response.status_code
        self.send_response(response.status_code)
        if "content-type" in response.headers:
            self.send_header("Content-Type", response.headers["content-type"])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET
    do_PUT = do_GET


def forward(test):
    http = test.enterContext(HTTPServer((HOST, 0), Wire))
    http.fixture = test
    thread = threading.Thread(target=http.serve_forever, args=(.02,), daemon=True)
    thread.start()
    test.addCleanup(thread.join, 5)
    test.addCleanup(http.shutdown)
    return http.server_port


def replace_ssh(test):
    test.enterContext(patch.object(pod_transport, "subprocess",
                                   SimpleNamespace(Popen=direct_pipe, PIPE=-1, DEVNULL=-3)))


class OriginalPipeline(unittest.TestCase):
    def test_restart_after_put_and_between_probe_and_submit(self):
        LowRamMonitor().preflight()
        from fastapi.testclient import TestClient
        from manager.pod_upload import upload
        from wdv3_server import app, contract, journal, manifest, uploads

        self.enterContext(loopback_only())
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "input"
        path.write_bytes(b"synthetic")
        entry = manifest.Original("a"*32, hashlib.sha256(path.read_bytes()).hexdigest(), 9, "png", 2, 1)
        p = contract.Plan(contract.PROTOCOL, "a"*32, 1, "tag", "ordinary", None,
                          (entry.commitment,), (1,), "b"*64, manifest.LIMITS, "c"*64, "d"*64)
        grants = dict(protocol=p.protocol, session_id=p.session_id, generation=1, role=p.role, plans=[p.sha256])
        queue = root / "queue"
        jid = journal.initialize(queue, (p,), grants)
        port = forward(self)
        replace_ssh(self)
        pin = root / "hosts"
        pin.write_text(f"{HOST} ssh-ed25519 AAAA")
        transport = pod_transport.SSHTransport(HOST, "fixture", 22, port, root / "key", pin, TOKEN)
        session = client.Session(p.protocol, transport.node, p.session_id, 1, jid, p.role,
                                 20, 10, int(time.time()) + 300)
        ledger = root / "ledger"
        ref, = client.provision(ledger, session, [client.Plan(p.sha256, 10)])
        api = client.PodClient(ledger, session, SimpleNamespace(active=lambda _: True), transport)
        self.posts, self.drop = [], False
        starts = []
        life = self.enterContext(ExitStack())

        def execute(plan, progress, cancelled):
            starts.append(plan.sha256)
            progress(1)
            return {}

        def restart():
            life.close()
            store = uploads.Uploads(root / "inputs", SimpleNamespace(plan=p, entries=(entry,)),
                                    lambda: manifest.Memory(2 << 30, 0))
            server = app.create_app(path=queue, token=TOKEN, journal_id=jid, grants=grants,
                plans=(p,), executor=execute, acceptance=lambda plan, result: result, staging=store)
            store.install(server)
            self.api = life.enter_context(TestClient(server, base_url="http://127.0.0.1"))

        def pending():
            with closing(sqlite3.connect(ledger)) as db:
                self.assertEqual(db.execute("SELECT sent,blocked,cost FROM jobs").fetchone(), (0, 0, 10))
                self.assertFalse(db.execute("SELECT 1 FROM uploaded").fetchone())
            self.assertFalse(starts)
            self.assertEqual(api.call(ref, "status")["state"], "awaiting_inputs")

        restart()
        pending()
        upload(api, ref, p, entry, path)
        self.assertEqual(api.call(ref, "status")["state"], "ready")
        restart()
        self.assertFalse((root / "inputs" / entry.ref).exists())
        self.assertEqual(api.call(ref, "submit")["state"], "awaiting_inputs")
        pending()
        upload(api, ref, p, entry, path)
        exchange = pod_transport.SSHTransport._exchange

        def race(ssh, method, route, *args):
            reply = exchange(ssh, method, route, *args)
            if route == "/v1/inputs/health":
                restart()
            return reply

        with patch.object(pod_transport.SSHTransport, "_exchange", race):
            self.assertEqual(api.call(ref, "submit")["state"], "awaiting_inputs")
        pending()
        upload(api, ref, p, entry, path)
        self.drop = True
        self.assertEqual(api.call(ref, "submit")["link"], "offline")
        with self.assertRaises(client.Denied):
            upload(api, ref, p, entry, path)
        self.assertEqual(api.call(ref, "submit")["link"], "online")
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0], self.posts[1])
        life.close()
        self.assertEqual(starts, [p.sha256])

    def test_inference_upload_roles(self):
        LowRamMonitor().preflight()
        from fastapi.testclient import TestClient
        from wdv3_server import contract, inference, journal, manifest, receipts

        payload = b"fixture"
        entry = manifest.Original("a"*32, hashlib.sha256(payload).hexdigest(), len(payload), "png", 2, 1)
        profiles = ({"name": "fixture"},)
        for role, factory, other in (("tag", inference.create_tag_app, inference.create_search_app),
                                     ("search", inference.create_search_app, inference.create_tag_app)):
            root = Path(self.enterContext(TemporaryDirectory()))
            plan = contract.Plan(contract.PROTOCOL, "a"*32, 1, role, contract.PARTITIONS[role],
                                 "b"*64 if role == "search" else None, (entry.commitment,), (1,),
                                 contract.digest(profiles), manifest.LIMITS, "c"*64, "d"*64)
            grants = dict(protocol=plan.protocol, session_id=plan.session_id, generation=1,
                          role=role, plans=[plan.sha256])
            path = root / "queue"
            jid = journal.initialize(path, (plan,), grants)
            args = dict(spec=inference.Inference(plan, (entry,), profiles), path=path, token=TOKEN,
                        grants=grants, journal_id=jid, directory=root / "archive", settings={},
                        workspace=manifest.Memory(1, 1), available=lambda: manifest.Memory(2 << 30, 0),
                        event=self.fail)
            if role == "search":
                env = receipts.Environment("fixture", "test.invalid ssh-ed25519 AAAA", 8189, "4"*32, "5"*64)
                args["environment_probe"] = lambda: env
            with self.assertRaises(ValueError):
                other(**args)
            headers = {"Authorization": "Bearer " + TOKEN, "Idempotency-Key": "f"*32}
            with TestClient(factory(**args), headers=headers) as http:
                if role == "search":
                    challenge = dict(session_id=plan.session_id, generation=1, journal_id=jid, nonce="1"*32)
                    reply = http.post("/v1/environment", json=challenge)
                    self.assertEqual(reply.json(), dict(challenge, environment=asdict(env)))
                self.assertEqual(http.post("/v1/jobs", json=plan.request(jid)).status_code, 409)
                for pin, status in (("0"*64, 403), (plan.sha256, 204)):
                    response = http.put("/v1/inputs/" + entry.ref, content=payload,
                                        headers={"X-Plan-SHA256": pin})
                    self.assertEqual(response.status_code, status)
        for role in ("prepare", "evaluate"):
            with self.assertRaises(ValueError):
                inference.Inference(replace(plan, role=role, partition=contract.PARTITIONS[role],
                    split_sha256=None if role == "prepare" else "b"*64), (entry,), profiles)

    def test_sealed_cdn_replay_and_local_grant(self):
        self.sealed_search(cdn=True)

    def test_search_put_volume_change(self):
        self.sealed_search(cdn=False)

    def sealed_search(self, *, cdn):
        LowRamMonitor().preflight()
        from fastapi import HTTPException
        from audit.test_optimizer_store import plan as baseline, versions
        from audit.test_pod_client import Fake, SESSION
        from manager import optimizer_data as data, pod_preparation as prep
        from manager.optimizer_api import OptimizerAccess
        from manager.optimizer_contract import digest
        from manager.optimizer_store import OptimizerStore
        from manager.pod_api import dispatch
        from wdv3_server import contract, manifest, receipts

        root = Path(self.enterContext(TemporaryDirectory()))
        entries = tuple(manifest.Original(f"{i:032x}", digest(i), len(str(i)), "png", 2, 1,
                                          f"{i:032x}" if cdn else None)
                        for i in range(500, 625))
        env = receipts.Environment("fixture", "prep.invalid ssh-ed25519 AAAA", 8189, "4"*32, "5"*64)
        key = b"K"*32
        catalog, campaign, _, isolation = self.prepare_catalog(root, entries, key, env)
        spec, = campaign.requests
        frames = [dict(ref=e.ref, image_sha256=e.image_sha256, pixel_sha256=digest(e.ref),
                       width=2, height=1, size=e.size, status="verified", format="PNG") for e in entries]
        payload = dict(spec.header(), frames=frames)
        envelope = dict(job_id="1"*32, plan_sha256=spec.plan.sha256,
                        result=dict(payload, mac=receipts.mac(key, payload)))
        with catalog.open(True) as db:
            args = db, campaign, (key,)
            prep.import_receipt(*args, 0, job_id=envelope["job_id"], envelope=envelope)
            split = prep.seal_split(*args, isolation, expected_plan_sha256=digest(prep.plan_split(*args)))
        base = baseline()
        profile = OptimizerStore(catalog).save_profile(base["profile"])
        grant = dict(split_id=split, token_sha256="b"*64, versions=versions(), pod_only=True,
                     profile_id=profile["id"], **{k: base[k] for k in ("hypothesis", "bounds", "metric", "budget")})
        config = dict(schema_version=1, operator_token_sha256="a"*64, grants={"alice": grant})
        path = catalog.data / "optimizer-access.json"
        path.write_text(json.dumps(config))
        access = OptimizerAccess(catalog)
        run = access.create_run("alice")
        node = isolation.search.node
        session = replace(SESSION, node=node)
        fake = Fake()
        fake.node = node
        fake.current = isolation.search
        nonces = []

        def observe(method, route, headers, blocks, length, timeout):
            self.assertEqual((method, route), ("POST", "/v1/environment"))
            request = json.loads(b"".join(blocks))
            nonce = request.pop("nonce")
            self.assertEqual(request, session.identity())
            self.assertNotIn(nonce, nonces)
            nonces.append(nonce)
            return dict(request, nonce=nonces[0] if fake.replay else nonce, environment=asdict(fake.current))

        fake.replay = False
        fake._exchange = observe
        with catalog.open(True) as db:
            scope = data.AccessContext("queue", split, run)
            selected = prep.search_entries(db, scope, campaign, (key,), node_sha256=node,
                                           search_environment=prep.LiveSearchEnvironment(session, fake))
            seal = data._split(db, split)["manifest_digest"]
        plan = contract.Plan(session.protocol, session.session_id, 1, "search", "search", seal,
                             tuple(e.commitment for e in selected), manifest.schedule(selected),
                             "c"*64, manifest.LIMITS, "d"*64, campaign.inventory.vocabulary_sha256)
        auth = dict(protocol=session.protocol, session_id=session.session_id, generation=1,
                    role="search", plans=[plan.sha256])
        ref, = client.provision(catalog.data / "pod-jobs.sqlite", session,
                                [client.Plan(plan.sha256, 10, "alice", run)])
        proof = root / "pod-approval.json"
        (catalog.data / "pod-v1.json").write_text(json.dumps(dict(session=asdict(session), approval=str(proof))))
        proof.write_text(json.dumps(dict(campaign=asdict(campaign), keys=[key.hex()],
                                         plans={ref: [asdict(plan), auth]})))
        api = configured_client(catalog.data, access=access)
        fake.lost_ack = True
        api.transport = api.lease = fake
        correct = api.approval
        fake.node = env.node
        with self.assertRaises(client.Denied):
            dispatch(access, "alice", ref, "submit", api)
        fake.node = node
        changed = replace(isolation.search, volume_id="9"*64)
        self.assertEqual(changed.node, node)
        if not cdn:
            from manager.pod_upload import upload
            entry = selected[0]
            source = root / "source.png"
            source.write_text(str(next(i for i in range(500, 625) if digest(i) == entry.image_sha256)))
            fake.put = lambda *args: fake.calls.append(("PUT", args[0]))
            self.assertEqual(dispatch(access, "alice", ref, "submit", api)["state"], "awaiting_inputs")
            fake.current = changed
            with self.assertRaises(client.Denied):
                upload(api, ref, plan, entry, source, grant="alice")
            self.assertFalse(fake.calls)
            fake.current = isolation.search
            upload(api, ref, plan, entry, source, grant="alice")
            self.assertEqual(fake.calls[-1], ("PUT", entry.ref))
            self.assertEqual(dispatch(access, "alice", ref, "submit", api)["state"], "awaiting_inputs")
            self.assertNotIn(("POST", "/v1/jobs"), fake.calls)
            return
        for expected in (0, 1):
            fake.replay = True
            with self.assertRaises(ValueError):
                dispatch(access, "alice", ref, "submit", api)
            fake.replay = False
            fake.current = changed
            with self.assertRaises(ValueError):
                dispatch(access, "alice", ref, "submit", api)
            fake.current = isolation.search
            before = len(nonces)
            api.approval = replace(correct, keys=(b"?"*32,))
            with self.assertRaises(ValueError):
                dispatch(access, "alice", ref, "submit", api)
            self.assertEqual(len(fake.calls), 2 * expected)
            self.assertEqual(len(nonces), before)
            api.approval = correct
            reply = dispatch(access, "alice", ref, "submit", api)
            self.assertEqual(len(nonces), before + 1)
            self.assertEqual(reply["link"], ("offline", "online")[expected])
        self.assertEqual(len(fake.started), 1)
        grant.update(pod_only=False, worker={})
        path.write_text(json.dumps(config))
        with patch("manager.optimizer_api.LocalWorker") as worker, self.assertRaises(HTTPException):
            OptimizerAccess(catalog)
        worker.assert_not_called()

    def test_operator_put(self):
        LowRamMonitor().preflight()
        self.enterContext(loopback_only())
        from fastapi.testclient import TestClient
        from PIL import Image
        from manager.pod_api import GuardLease
        from manager.pod_upload import upload
        from wdv3_server import journal, manifest, prepare, receipts

        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "operator-only.jpg"
        with Image.new("RGB", (5, 5), "green") as image:
            image.save(path)
        data = path.read_bytes()
        port = forward(self)
        replace_ssh(self)
        pin = root / "hosts"
        pin.write_text(f"{HOST} ssh-ed25519 AAAA")
        transport = pod_transport.SSHTransport(HOST, "fixture", 22, port, root / "key", pin, TOKEN)
        key = b"K"*32
        entry = manifest.Original("a"*32, hashlib.sha256(data).hexdigest(), len(data), "jpg", 5, 5)
        env = receipts.Environment("fixture", pin.read_text(), port, "4"*32, "5"*64)
        catalog, campaign, grants, isolation = self.prepare_catalog(root, (entry,), key, env)
        for change in (dict(boot_id=env.boot_id), dict(volume_id=env.volume_id),
                       dict(host_pin="other.invalid ssh-ed25519 AAAA")):
            with self.assertRaises(ValueError):
                replace(isolation, search=replace(isolation.search, **change)).validate(campaign)
        spec, = campaign.requests
        plan, challenge = spec.plan, spec.challenge
        journal_path = root / "queue"
        jid = journal.initialize(journal_path, (plan,), grants)
        api = prepare.create_prepare_app(path=journal_path, token=TOKEN, journal_id=jid,
            spec=spec, key=key, runtime=challenge, grants=grants,
            available=lambda: manifest.Memory(2 << 30, 0))
        self.api = self.enterContext(TestClient(api, base_url="http://127.0.0.1"))
        session = client.Session(plan.protocol, transport.node, plan.session_id, 1, jid,
                                 plan.role, 20, 10, int(time.time()) + 300)
        ledger = root / "ledger"
        ref, = client.provision(ledger, session, [client.Plan(plan.sha256, 10)])
        lease = root / "lease"
        lease.write_text(json.dumps(dict(active=True, session=asdict(session), until=int(time.time())+55)))
        operator = client.PodClient(ledger, session, GuardLease(lease), transport)
        approval = Approval(catalog, campaign, (key,), {ref: (plan, grants)})
        bad_inventory = replace(campaign.inventory, inventory_receipt_sha256="7"*64)
        with patch.object(pod_transport.SSHTransport, "_exchange") as network:
            operator.approval = approval
            pin.write_text(f"{HOST} ssh-ed25519 CCCC")
            with self.assertRaises(client.Denied):
                upload(operator, ref, plan, entry, path)
            with self.assertRaises(client.Denied):
                operator.call(ref, "submit")
            pin.write_text(env.host_pin)
            for bad in (None, replace(approval, keys=(b"?"*32,)),
                        replace(approval, campaign=replace(campaign, inventory=bad_inventory)),
                        replace(approval, plans={ref: (plan, {})})):
                operator.approval = bad
                with self.assertRaises(client.Denied):
                    upload(operator, ref, plan, entry, path)
                with self.assertRaises((client.Denied, ValueError)):
                    operator.call(ref, "submit")
            network.assert_not_called()
        operator.approval = approval
        self.assertEqual(operator.call(ref, "submit")["state"], "awaiting_inputs")
        upload(operator, ref, plan, entry, path)
        self.assertEqual(self.upload_status, 204)
        operator.call(ref, "submit")
        for _ in range(5):
            if operator.call(ref, "status")["state"] == "completed":
                break
        operator.call(ref, "result")
        envelope = operator.preparation_envelope(ref)
        self.assertEqual(envelope["plan_sha256"], plan.sha256)
        from manager.pod_preparation import import_receipt
        with catalog.open(True) as db:
            import_receipt(db, campaign, (key,), 0, job_id=envelope["job_id"], envelope=envelope)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM pod_prepare_consumed").fetchone()[0], 1)
        with patch.object(pod_transport.SSHTransport, "_exchange") as network:
            with self.assertRaises(ValueError):
                operator.call(ref, "submit")
            with self.assertRaises(client.Denied):
                upload(operator, ref, plan, entry, path)
            network.assert_not_called()
        with self.assertRaises(pod_transport.Conflict):
            transport.put(entry.ref, plan.sha256, entry.size, [data], time.monotonic()+3)
        self.assertEqual(self.upload_status, 409)

    def prepare_catalog(self, root, entries, key, env):
        from manager.catalog import Catalog
        from manager import optimizer_data, pod_preparation as prep
        from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
        from manager.optimizer_contract import digest
        from wdv3_server.receipts import Challenge, Environment

        catalog = Catalog(root / "manager")
        pilots = sorted(optimizer_data.REVEALED_PILOT_IMAGE_SHA256)
        posts = tuple(Post(i, None, f"{i:032x}") for i in range(1, 15)) + tuple(
            Post(i, None, e.cdn_md5 or f"{i:032x}") for i, e in enumerate(entries, 15))
        prior = tuple(Prior(p.md5, f"{100+i:064x}", f"{200+i:064x}", p.id if i < 12 else None,
                            pilots[i] if i < len(pilots) else None)
                      for i, p in enumerate(posts[:14]))
        candidates = tuple(Candidate(i, e, digest(["label", i])) for i, e in enumerate(entries, 15))
        receipt = inventory_receipt(posts, prior, candidates, "e"*64)
        inventory = Inventory(posts, prior, candidates, "e"*64, digest(receipt))
        search = Environment("fixture", "search.invalid ssh-ed25519 BBBB", 8189, "6"*32, "7"*64)
        isolation = prep.Isolation(inventory.commitment, (env,), search, True)
        challenge = Challenge("1"*32, env.node, "2"*64, "3"*64, isolation.evidence_sha256, env.commitment)
        campaign = prep.Campaign.build(inventory, [("b"*32, 1, challenge)])
        plan = campaign.requests[0].plan
        grants = dict(protocol=plan.protocol, session_id=plan.session_id, generation=1,
                      role=plan.role, plans=[plan.sha256])
        hashes = (hashlib.sha256(key).hexdigest(),)
        audit = prep.audit_payload(receipt, isolation, grants["plans"], hashes)
        operator_key = b"O"*32
        with catalog.open(True) as db:
            optimizer_data._register_pixels(db, [dict(image_sha256=h, pixel_sha256=prior[i].pixel_sha256)
                                                  for i, h in enumerate(pilots)])
            prep.provision(db, campaign, inventory_sha256=inventory.commitment,
                           grants=(grants,), key_hashes=hashes, inventory_receipt=receipt,
                           isolation=isolation, operator_key=operator_key,
                           audit_mac=hmac.digest(operator_key, audit, "sha256").hex())
        return catalog, campaign, grants, isolation


class Pipeline(unittest.TestCase):
    def setUp(self):
        LowRamMonitor().preflight()
        self.enterContext(loopback_only())
        from audit.test_optimizer_api import OptimizerAPITest
        from manager.optimizer_api import OptimizerAccess
        from wdv3_server import contract, simulation, journal

        self.assertEqual(pod_transport.RESULT_BYTES, 61440)
        self.assertEqual(journal.RESULT_LIMIT, pod_transport.RESULT_BYTES)
        self.agent = OptimizerAPITest()
        self.addCleanup(self.agent.doCleanups)
        self.agent.setUp()
        grant = self.agent.grants["grant-0"]
        grant.pop("worker")
        grant.pop("evaluation")
        grant["pod_only"] = True
        self.catalog = self.agent.catalog
        self.directory = self.catalog.data
        self.agent.http = self.agent.client()
        self.addCleanup(self.agent.http.close)
        access = OptimizerAccess(self.catalog)
        self.assertNotIn("grant-0", access.queues)
        self.run_id = access.create_run("grant-0")
        self.plans = tuple(contract.Plan(
            contract.PROTOCOL, "a"*32, 1, "search", "search", "b"*64,
            (contract.digest(i), contract.digest(i+1)), (2,), "c"*64, "d"*64, "e"*64, "f"*64)
            for i in (0, 2, 4))
        self.grants = dict(protocol=contract.PROTOCOL, role="search", session_id="a"*32,
                           generation=1, plans=[plan.sha256 for plan in self.plans])
        self.posts, self.locks, self.starts = [], [], []
        self.drop, self.extra = True, b""
        self.started, self.release = threading.Event(), threading.Event()
        self.simulation = simulation
        self.new_server("original")
        self.port = forward(self)

    def new_server(self, name):
        from fastapi.testclient import TestClient
        from wdv3_server import app, journal

        self.path = self.directory / name
        self.jid = journal.initialize(self.path, self.plans, self.grants)
        api = app.create_app(path=self.path, token=TOKEN, journal_id=self.jid,
                             plans=self.plans, grants=self.grants,
                             executor=self.execute, acceptance=self.accept)
        life = self.enterContext(ExitStack())
        self.stop_server = life.close
        self.api = life.enter_context(TestClient(api, base_url="http://127.0.0.1"))
        life.callback(self.release.set)

    def execute(self, plan, progress, cancelled):
        self.starts.append(plan.sha256)

        def step(count):
            progress(count)
            if count == 1:
                self.started.set()
                if not self.release.wait(15):
                    raise TimeoutError
        return self.simulation.execute(plan, step, cancelled)

    def accept(self, plan, raw):
        public = self.simulation.accept(plan, raw)
        public["padding"] = "я"
        envelope = dict(job_id="0"*32, plan_sha256=plan.sha256, result=public)
        size = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode())
        public["padding"] += "x" * (61440 - size)
        return public

    def connect(self, real=False):
        if real:
            port, pin, self.channels = self.enterContext(ssh_listener(self.directory, self.port))
        else:
            port, pin = 2222, "ssh-ed25519 AAAA"
            replace_ssh(self)
        ssh = dict(host=HOST, user="fixture", ssh_port=port, api_port=self.port)
        (self.directory / "pod-known-hosts").write_text(f"[{HOST}]:{port} {pin}\n")
        (self.directory / "pod-token").write_text(TOKEN)
        node = pod_transport.SSHTransport(**ssh, identity=self.directory / "pod-key",
                                         known_hosts=self.directory / "pod-known-hosts", token=TOKEN).node
        self.session = client.Session("pod-compute-v1", node, "a"*32, 1, self.jid, "search",
                                      40, 10, int(time.time()) + 300)
        self.settings = self.directory / "pod-v1.json"
        self.settings.write_text(json.dumps(dict(session=asdict(self.session), ssh=ssh,
                                                 approval=str(self.directory.parent / "simulated.json"))))
        self.lease = self.directory / "pod-lease.json"
        self.lease.write_text(json.dumps(dict(active=True, session=asdict(self.session),
                                             until=int(time.time()) + 59)))
        self.ledger = self.directory / "pod-jobs.sqlite"
        self.refs = client.provision(self.ledger, self.session, [
            client.Plan(p.sha256, 10, "grant-0", self.run_id) for p in self.plans])
        # This multi-plan simulator tests transport only; the sealed CDN test below
        # exercises the real single-manifest authorization.
        def simulated(directory, catalog, access):
            return Approval(catalog, None, (), dict(zip(self.refs, [(p, {}) for p in self.plans])), access)
        self.enterContext(patch("manager.pod_api.load_approval", simulated))
        self.enterContext(patch("manager.pod_preparation.authorize_search",
                                return_value=(SimpleNamespace(cdn_md5="fixture"),)))

    def call(self, action, index=0, *, status=200, token=0):
        LowRamMonitor().preflight()
        response = self.agent.req("POST", f"/api/optimizer/pod/{action}/{self.refs[index]}",
                                  token=self.agent.tokens[token], body={})
        self.assertEqual(response.status_code, status, response.text[:120])
        self.assertNotIn(TOKEN, response.text)
        return response.json()

    def finish(self, index, state):
        self.release.set()
        for _ in range(5):
            if self.call("status", index)["state"] == state:
                return
        self.fail("simulator did not reach expected terminal state")

    def recovery(self):
        self.assertEqual(self.call("submit")["link"], "offline")
        self.assertTrue(self.started.wait(3))
        # Each HTTP call builds a new configured_client from the durable files.
        replay = self.call("submit")
        self.assertEqual((replay["state"], replay["completed"]), ("running", 1))
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0], self.posts[1])
        self.assertEqual(self.locks, [True, True])
        self.assertEqual(self.starts, [self.plans[0].sha256])
        self.finish(0, "completed")
        result = self.call("result")
        self.assertEqual(self.envelope, 61440)
        self.assertEqual(result["result"], {"processed": 2})
        self.assertNotIn("padding", str(result))
        self.started.clear()
        self.release.clear()
        self.call("submit", 1)
        self.assertTrue(self.started.wait(3))
        self.assertEqual(self.call("cancel", 1)["state"], "cancel_requested")
        self.finish(1, "cancelled")
        self.assertNotIn("result", self.call("result", 1))
        self.stop_server()
        self.lease.unlink()
        (self.directory / "pod-token").unlink()
        self.settings.write_text(json.dumps(dict(session=asdict(self.session))))
        self.assertIsNone(configured_client(self.directory).transport)
        self.assertEqual(self.call("result"), dict(result, link="cached"))

    def test_loopback(self):
        self.connect()
        self.recovery()

    def test_expired_lease_is_temporary_only_for_owner(self):
        self.connect()
        self.assertEqual(self.call("status")["state"], "ready")  # CDN only
        old = self.lease.read_bytes()
        self.lease.write_text(json.dumps(dict(active=False)))
        self.assertEqual(self.call("submit")["link"], "paused")
        self.call("submit", token=1, status=403)
        self.lease.write_bytes(old)
        self.drop = False
        original = pod_transport.SSHTransport.request
        def expire(ssh, method, path, *args):
            if path == "/v1/jobs":
                self.lease.write_text(json.dumps(dict(active=False)))
            return original(ssh, method, path, *args)
        with patch.object(pod_transport.SSHTransport, "request", expire):
            self.assertEqual(self.call("submit")["link"], "paused")
        self.assertFalse(self.posts)
        self.lease.write_bytes(old)
        self.assertEqual(self.call("submit")["link"], "online")
        self.assertEqual(len(self.posts), 1)

    @unittest.skipUnless(importlib.util.find_spec("asyncssh") and shutil.which("ssh"),
                         "requires already installed AsyncSSH and OpenSSH")
    def test_ssh(self):
        with patch.dict(os.environ, SSH_AUTH_SOCK="", SSH_ASKPASS_REQUIRE="never"):
            self.connect(real=True)
            self.recovery()
            self.assertTrue(self.channels)

    def test_oversize_wire(self):
        self.connect()
        self.drop = False
        self.extra = b" "  # valid JSON, one byte beyond the limit
        self.call("submit")
        self.finish(0, "completed")
        result = self.call("result")
        self.assertEqual(self.envelope, 61440)
        self.assertEqual(result["link"], "blocked")
        self.assertNotIn("result", result)

    def test_journal_loss(self):
        self.connect()
        self.assertEqual(self.call("submit")["link"], "offline")
        self.assertTrue(self.started.wait(3))
        self.stop_server()
        self.path.unlink()
        self.new_server("replacement")
        self.assertEqual(self.call("submit")["link"], "blocked")
        self.call("submit", 1, status=403)
        self.assertEqual(len(self.posts), 1)
        self.ledger.unlink()
        self.call("submit", status=403)
        self.assertFalse(self.ledger.exists())
        self.assertEqual(len(self.starts), 1)

    def test_grant_boundary(self):
        self.connect()
        self.call("submit", token=1, status=403)
        for tail in ("frames", "frames/" + "a"*32 + "/preview", "report"):
            response = self.agent.req("GET", f"/api/optimizer/runs/{self.run_id}/{tail}",
                                      token=self.agent.tokens[0])
            self.assertEqual(response.status_code, 403)
        for route, payload in (("series/advance", {}), ("series/enqueue", {"candidates": [[]]}),
                               ("plan", {"candidates": [[]], "check_cache": True})):
            response = self.agent.req("POST", f"/api/optimizer/runs/{self.run_id}/{route}",
                                      token=self.agent.tokens[0], body=payload)
            self.assertEqual(response.status_code, 403)
        self.assertTrue(self.agent.start(1))
        with self.catalog.open(True) as db:
            db.execute("INSERT INTO optimizer_split_reveals(split,source,reason) VALUES(?,?,?)",
                       (self.agent.splits[0], "fixture", "closed before submit"))
        self.call("submit", status=403)
        self.assertFalse(self.posts)


if __name__ == "__main__":
    unittest.main()
