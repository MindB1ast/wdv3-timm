import asyncio
import sys
import tempfile
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from io import BytesIO

try:
    from PIL import Image
except ImportError:  # venv-http (MCP stdio tests) has no PIL
    Image = None

from manager import dot_research_visual as visual
from manager.dot_research_visual import VisualBuffer, VisualError, prepare_search_image

SUBJECT = "auth0|visual-subject-0001"
CYCLE = "cycle-visual-1"
TASK = "task_visualfixture1"
NOW = 1_700_000_000.0


def png_bytes(size=(6, 4), color=(200, 30, 30)):
    if Image is not None:
        buf = BytesIO()
        with Image.new("RGB", size, color) as img:
            img.save(buf, format="PNG")
        return buf.getvalue()
    # Minimal valid RGB PNG without PIL (stdlib only).
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    width, height = size
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class BufferTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.buffer = VisualBuffer(Path(self.tmp.name) / "buf")

    def put(self, data=None, **kw):
        kw.setdefault("cycle_ref", CYCLE)
        kw.setdefault("task_id", TASK)
        kw.setdefault("claim_no", 1)
        kw.setdefault("subject", SUBJECT)
        kw.setdefault("now", NOW)
        kw.setdefault("ttl_s", 60)
        return self.buffer.put(data or png_bytes(), width=6, height=4, **kw)

    def test_put_load_verify_happy(self):
        entry = self.put()
        self.assertEqual(entry.confirmed_sha256, "")  # never auto-confirmed
        raw, loaded = self.buffer.load(entry.handle, now=NOW + 1)
        self.assertEqual(raw, png_bytes())
        self.assertEqual(loaded.sha256, entry.sha256)
        with self.assertRaises(VisualError):
            self.buffer.verify_and_load(
                entry.handle, subject=SUBJECT, cycle_ref=CYCLE, task_id=TASK, claim_no=1,
                permission_check=lambda e: True, now=NOW + 1,
            )
        with self.assertRaises(VisualError):
            self.buffer.confirm(entry.handle, "0" * 64, now=NOW + 1)
        self.buffer.confirm(entry.handle, entry.sha256, now=NOW + 1)
        raw2, _e = self.buffer.verify_and_load(
            entry.handle, subject=SUBJECT, cycle_ref=CYCLE, task_id=TASK, claim_no=1,
            permission_check=lambda e: True, now=NOW + 1,
        )
        self.assertEqual(raw2, raw)

    def test_verify_mismatches_fail_closed(self):
        entry = self.put()
        self.buffer.confirm(entry.handle, entry.sha256, now=NOW + 1)
        base = dict(subject=SUBJECT, cycle_ref=CYCLE, task_id=TASK, claim_no=1, permission_check=lambda e: True, now=NOW + 1)
        for override in (
            {"subject": "auth0|other"},
            {"cycle_ref": "other-cycle"},
            {"task_id": "other-task"},
            {"claim_no": 2},
            {"permission_check": lambda e: False},
            {"permission_check": None},
        ):
            with self.assertRaises(VisualError):
                self.buffer.verify_and_load(entry.handle, **{**base, **override})

    def test_expiry_purges_and_limits(self):
        entry = self.put()
        with self.assertRaises(VisualError):
            self.buffer.load(entry.handle, now=NOW + 61)
        with self.assertRaises(VisualError):
            self.buffer.load(entry.handle, now=NOW)  # purged
        for _ in range(4):
            self.put(now=NOW)
        with self.assertRaises(VisualError):
            self.put(now=NOW)  # 5th for same claim
        with self.assertRaises(VisualError):
            self.buffer.put(b"x" * (256 * 1024 + 1), cycle_ref=CYCLE, task_id=TASK, claim_no=2,
                            subject=SUBJECT, width=1, height=1, now=NOW)

    def test_revoke(self):
        e1 = self.put()
        e2 = self.buffer.put(png_bytes(), cycle_ref=CYCLE, task_id="task-other", claim_no=1,
                             subject=SUBJECT, width=6, height=4, now=NOW, ttl_s=60)
        self.assertEqual(self.buffer.revoke(task_id=TASK), 1)
        with self.assertRaises(VisualError):
            self.buffer.load(e1.handle, now=NOW)
        raw, _ = self.buffer.load(e2.handle, now=NOW)
        self.assertTrue(raw)


class FakeDB:
    def execute(self, sql, params=()):
        return None


class FakeCatalog:
    @contextmanager
    def open(self, write=False):
        yield FakeDB()


class FakeAPI:
    def __init__(self, root):
        self.catalog = FakeCatalog()
        self.queues = {"grant-a": SimpleNamespace(worker=SimpleNamespace(settings={"dataset_root": str(root)}))}

    def run_access(self, db, name, run_id, surface, *, search=False):
        assert search is True
        return ("grant-a", SimpleNamespace(split_id="split-1", run_id=run_id))


class PrepareTest(unittest.TestCase):
    def setUp(self):
        if Image is None:
            self.skipTest("PIL unavailable in this venv")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "dataset"
        self.root.mkdir()
        # 8x6 image with EXIF orientation 6 -> oriented becomes 6x8.
        path = self.root / "f1.png"
        with Image.new("RGB", (8, 6), (10, 20, 30)) as img:
            exif = Image.Exif()
            exif[274] = 6
            img.save(path, format="PNG", exif=exif.tobytes())
        self.raw = path.read_bytes()
        self.buffer = VisualBuffer(Path(self.tmp.name) / "buf")

    def prepare(self, bbox=None, coordinator_store=None):
        api = FakeAPI(self.root)
        with (
            patch.object(visual.data, "guard_api_params", return_value={}),
            patch.object(
                visual.data, "resolve_frame",
                return_value={"id": "f1.png", "image_sha256": sha256(self.raw).hexdigest()},
            ),
        ):
            return prepare_search_image(
                api, "grant-a", "run-1", "internal-ref", self.buffer,
                cycle_ref=CYCLE, task_id=TASK, claim_no=1, subject=SUBJECT, bbox=bbox, ttl_s=60,
                coordinator_store=coordinator_store,
            )

    def test_cycle_binding_and_pins(self):
        store = FakeStore()

        class BoundStore(FakeStore):
            def get_cycle(self, cycle_id):
                return {
                    "recipient": SUBJECT,
                    "state": "awaiting_dot",
                    "deadline_at": __import__("time").time() + 3600,
                    "grant_name": "grant-a",
                    "permissions": [
                        {"grant_name": "grant-a", "run_id": "run-1",
                         "snapshot_digest": self.snap_dig, "versions_digest": self.vers_dig}
                    ],
                }

        bound = BoundStore()
        with (
            patch.object(visual.data, "search_snapshot", return_value=SNAPSHOT_FIXTURE),
            patch.object(visual.store_module, "run", return_value={"versions": VERSIONS_FIXTURE}),
        ):
            entry = self.prepare(coordinator_store=bound)
        self.assertEqual(entry.grant_name, "grant-a")
        self.assertEqual(entry.run_id, "run-1")
        self.assertEqual(entry.snapshot_digest, bound.snap_dig)
        self.assertEqual(entry.kind, "user")
        # Wrong recipient bound cycle -> denied.
        class WrongRecipient(BoundStore):
            def get_cycle(self, cycle_id):
                cycle = super().get_cycle(cycle_id)
                cycle["recipient"] = "auth0|someone-else"
                return cycle

        with self.assertRaises(VisualError):
            self.prepare(coordinator_store=WrongRecipient())
        # Task not attached to the cycle -> denied.
        class NoIntent(BoundStore):
            def intents(self, cycle_id, limit=100):
                return []

        with self.assertRaises(VisualError):
            self.prepare(coordinator_store=NoIntent())

    def test_orientation_and_metadata_stripped(self):
        entry = self.prepare()
        self.assertEqual((entry.width, entry.height), (6, 8))  # EXIF-rotated
        raw, _ = self.buffer.load(entry.handle)
        self.assertNotIn(b"eXIf", raw)
        with Image.open(BytesIO(raw)) as img:
            self.assertEqual(img.size, (6, 8))

    def test_crop_exact(self):
        entry = self.prepare(bbox=(1, 1, 4, 5))
        self.assertEqual((entry.width, entry.height), (3, 4))
        self.assertEqual(entry.bbox, (1, 1, 4, 5))

    def test_bad_bbox_rejected(self):
        with self.assertRaises(VisualError):
            self.prepare(bbox=(5, 5, 5, 9))


class AuthWrapperTest(unittest.TestCase):
    def test_subject_only_from_token(self):
        from fastapi.testclient import TestClient

        from manager.dot_research_visual_mcp import VisualAuthApp

        async def inner(scope, receive, send):
            headers = dict(scope.get("headers") or [])
            body = headers.get(b"x-visual-subject", b"").decode()
            payload = body.encode()
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-length", str(len(payload)).encode())]})
            await send({"type": "http.response.body", "body": payload})

        class FakeVerifier:
            def verify(self, authorization):
                if authorization == "Bearer good-token":
                    return SUBJECT
                raise ValueError("bad token")

        client = TestClient(VisualAuthApp(inner, FakeVerifier()), raise_server_exceptions=False)
        self.assertEqual(client.post("/mcp", json={}).status_code, 401)
        self.assertEqual(client.post("/mcp", json={}, headers={"Authorization": "Bearer nope"}).status_code, 401)
        ok = client.post(
            "/mcp", json={},
            headers={"Authorization": "Bearer good-token", "x-visual-subject": "auth0|spoofed"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.text, SUBJECT)  # spoofed header stripped, token wins


SNAPSHOT_FIXTURE = {
    "schema_version": 1,
    "frames": [
        {"id": "group1/frame01", "image_sha256": "a" * 64, "label_status": "none"},
    ],
}
VERSIONS_FIXTURE = {"models": "m1", "rules": "r1", "code": "c1", "metric_policy": "p1"}


class _BrokerDB:
    def execute(self, sql, params=()):
        return None


class BrokerFakeCatalog:
    @contextmanager
    def open(self, write=False):
        yield _BrokerDB()


class BrokerFakeAPI:
    catalog = BrokerFakeCatalog()

    def run_access(self, db, name, run_id, surface, *, search=False):
        assert search is True
        return (name or "grant-a", SimpleNamespace(split_id="split-1", run_id=run_id))


class FakeStore:
    def __init__(self, state="awaiting_dot", recipient=SUBJECT):
        self.state = state
        self.recipient = recipient
        self.pending = []
        from manager.optimizer_contract import digest as _digest, snapshot_digest as _sd

        self.snap_dig = _sd(SNAPSHOT_FIXTURE)
        self.vers_dig = _digest(VERSIONS_FIXTURE)

    def get_cycle(self, cycle_id):
        if cycle_id != CYCLE:
            return None
        return {
            "recipient": self.recipient,
            "state": self.state,
            "deadline_at": __import__("time").time() + 3600,
            "grant_name": "grant-a",
            "permissions": [
                {
                    "grant_name": "grant-a",
                    "run_id": "run-1",
                    "snapshot_digest": self.snap_dig,
                    "versions_digest": self.vers_dig,
                }
            ],
        }

    def intents(self, cycle_id, limit=100):
        return [{"task_ref": TASK}] if cycle_id == CYCLE else []

    def pending_commands(self, cycle_id):
        return list(self.pending)

    def needs_reconciliation(self, cycle_id):
        return {"reasons": ["stop_pending_confirmation"] if self.pending else []}


def fake_sender_status(claim_count=1, state="claimed", lease_offset=120):
    async def status(task_id, subject):
        from datetime import datetime, timedelta, timezone

        return {
            "task_id": task_id,
            "target_principal": subject,
            "state": state,
            "claim_count": claim_count,
            "lease_expires_at": (datetime.now(timezone.utc) + timedelta(seconds=lease_offset)).isoformat(),
        }

    return status


class BrokerTest(unittest.TestCase):
    def setUp(self):
        from manager.dot_research_visual_broker import VisualBroker
        from manager.dot_research_visual_gate import generate_blind_key, sign_gate_record

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.buffer = VisualBuffer(Path(self.tmp.name) / "buf")
        self.store = FakeStore()
        _key = generate_blind_key()
        answers = {
            item["id"]: {"shape": item["shape"], "color": item["color"], "position": item["position"]}
            for item in _key["items"]
        }
        self.gate_record = sign_gate_record(
            _key, answers, subject=SUBJECT, cycle_ref="gate-cycle-1",
            integration_version="1", signing_key=b"test-gate-key",
        )
        self.broker = VisualBroker(
            buffer=self.buffer, store=self.store,
            sender_status=fake_sender_status(),
            gate_loader=lambda: self.gate_record,
            gate_key=b"test-gate-key",
            integration_version="1",
            api=BrokerFakeAPI(), now_fn=lambda: NOW + 1,
        )
        patcher1 = patch("manager.dot_research_visual_broker.data.search_snapshot", return_value=SNAPSHOT_FIXTURE)
        patcher2 = patch("manager.dot_research_visual_broker.store_mod.run", return_value={"versions": VERSIONS_FIXTURE})
        patcher1.start(); patcher2.start()
        self.addCleanup(patcher1.stop); self.addCleanup(patcher2.stop)

    def entry(self, kind="control", claim_no=1, confirm=True):
        entry = self.buffer.put(
            png_bytes(), cycle_ref=CYCLE, task_id=TASK, claim_no=claim_no,
            subject=SUBJECT, width=6, height=4, now=NOW, ttl_s=120, kind=kind,
            grant_name="grant-a", run_id="run-1",
            snapshot_digest=self.store.snap_dig, versions_digest=self.store.vers_dig,
        )
        if confirm:
            self.buffer.confirm(entry.handle, entry.sha256, now=NOW + 1)
            entry = self.buffer.load(entry.handle, now=NOW + 1)[1]
        return entry

    def test_control_issue_and_cycle_limit(self):
        entry = self.entry()
        raw, _e = self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        self.assertEqual(raw, png_bytes())
        for _ in range(3):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)  # 5th in cycle

    def test_unconfirmed_denied(self):
        entry = self.entry(confirm=False)
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)

    def test_user_kind_requires_signed_gate(self):
        entry = self.entry(kind="user")
        raw, _e = self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        self.assertEqual(raw, png_bytes())
        # unsigned / forged gate record
        forged = {**self.gate_record, "passed": True, "signature": "0" * 64}
        self.broker.gate_loader = lambda: forged
        entry2 = self.entry(kind="user")
        with self.assertRaises(Exception):
            self.broker.issue(entry2.handle, SUBJECT, now=NOW + 1)
        # gate record bound to the user cycle itself is not a separate gate cycle
        from manager.dot_research_visual_gate import generate_blind_key, sign_gate_record

        _key2 = generate_blind_key()
        answers = {
            i["id"]: {"shape": i["shape"], "color": i["color"], "position": i["position"]}
            for i in _key2["items"]
        }
        same_cycle = sign_gate_record(
            _key2, answers, subject=SUBJECT, cycle_ref=CYCLE,
            integration_version="1", signing_key=b"test-gate-key",
        )
        self.broker.gate_loader = lambda: same_cycle
        with self.assertRaises(Exception):
            self.broker.issue(entry2.handle, SUBJECT, now=NOW + 1)

    def test_live_checks_deny(self):
        entry = self.entry()
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, "auth0|other", now=NOW + 1)
        self.store.state = "paused"
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        self.store.state = "awaiting_dot"
        self.store.pending = [{"action": "stop"}]
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        self.store.pending = []
        from manager.dot_research_visual_broker import VisualBroker

        broker2 = VisualBroker(buffer=self.buffer, store=self.store,
                               sender_status=fake_sender_status(claim_count=99),
                               gate_loader=lambda: self.gate_record, gate_key=b"test-gate-key",
                               integration_version="1", api=BrokerFakeAPI(), now_fn=lambda: NOW + 1)
        with self.assertRaises(Exception):
            broker2.issue(entry.handle, SUBJECT, now=NOW + 1)

        async def down(task_id, subject):
            raise RuntimeError("sender down")

        broker3 = VisualBroker(buffer=self.buffer, store=self.store, sender_status=down,
                               gate_loader=lambda: self.gate_record, gate_key=b"test-gate-key",
                               integration_version="1", api=BrokerFakeAPI(), now_fn=lambda: NOW + 1)
        with self.assertRaises(Exception):
            broker3.issue(entry.handle, SUBJECT, now=NOW + 1)

    def test_corrupt_ledger_fails_closed(self):
        entry = self.entry()
        ledger = Path(self.tmp.name) / "buf" / "issuance-ledger.json"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text("{garbage", encoding="utf-8")
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)
        ledger.write_text('{"cycle-visual-1": "four"}', encoding="utf-8")
        with self.assertRaises(Exception):
            self.broker.issue(entry.handle, SUBJECT, now=NOW + 1)



class McpHttpIntegrationTest(unittest.TestCase):
    def test_streamable_http_with_jwt_and_broker(self):
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError:
            self.skipTest("mcp client unavailable in this venv")
        import asyncio
        import base64 as _b64
        import json as _json
        import threading
        import time as _time

        import uvicorn
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding, rsa

        from dot_bridge.auth import TokenVerifier
        from dot_bridge.config import BridgeConfig
        from manager.dot_research_visual_broker import VisualBroker, make_server
        from manager.dot_research_visual_mcp import VisualMcpConfig, make_app

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pub = key.public_key().public_numbers()

        def b64u(n):
            b = n.to_bytes((n.bit_length() + 7) // 8, "big")
            return _b64.urlsafe_b64encode(b).rstrip(b"=").decode()

        jwks = {"keys": [{"kty": "RSA", "kid": "test-key", "n": b64u(pub.n), "e": b64u(pub.e)}]}
        issuer = "https://issuer.example.test/"
        aud = "https://dot-bridge.example.com/mcp"
        verifier = TokenVerifier(
            BridgeConfig(
                jwt_issuer=issuer, jwt_audience=aud, jwt_jwks_url="https://issuer.example.test/jwks",
                jwt_allowed_subjects=frozenset({SUBJECT}), jwt_required_scopes=frozenset({"dotbridge:visual"}),
            ),
            jwks_fetcher=lambda url: jwks,
        )

        def sign(sub=SUBJECT, scope="dotbridge:visual"):
            now = int(_time.time())
            head = {"alg": "RS256", "kid": "test-key", "typ": "JWT"}
            pay = {"iss": issuer, "aud": aud, "sub": sub, "scope": scope,
                   "iat": now, "nbf": now - 5, "exp": now + 600}

            def enc(obj):
                return _b64.urlsafe_b64encode(_json.dumps(obj, separators=(",", ":")).encode()).rstrip(b"=").decode()

            si = enc(head) + "." + enc(pay)
            sig = key.sign(si.encode(), padding.PKCS1v15(), hashes.SHA256())
            return si + "." + _b64.urlsafe_b64encode(sig).rstrip(b"=").decode()

        with tempfile.TemporaryDirectory() as tmp:
            buffer = VisualBuffer(Path(tmp) / "buf")
            _store_for_digests = FakeStore()
            entry = buffer.put(
                png_bytes(), cycle_ref=CYCLE, task_id=TASK, claim_no=1,
                subject=SUBJECT, width=6, height=4, kind="control",
                grant_name="grant-a", run_id="run-1",
                snapshot_digest=_store_for_digests.snap_dig,
                versions_digest=_store_for_digests.vers_dig,
            )
            buffer.confirm(entry.handle, entry.sha256)

            class Store(FakeStore):
                def get_cycle(self, cycle_id):
                    return {
                        "recipient": SUBJECT,
                        "state": "awaiting_dot",
                        "deadline_at": _time.time() + 3600,
                        "grant_name": "grant-a",
                        "permissions": [
                            {
                                "grant_name": "grant-a",
                                "run_id": "run-1",
                                "snapshot_digest": self.snap_dig,
                                "versions_digest": self.vers_dig,
                            }
                        ],
                    }

            async def sender_status(task_id, subject):
                from datetime import datetime, timedelta, timezone

                return {
                    "task_id": task_id, "target_principal": subject, "state": "claimed",
                    "claim_count": 1,
                    "lease_expires_at": (datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat(),
                }

            broker = VisualBroker(
                buffer=buffer, store=Store(), sender_status=sender_status,
                gate_loader=lambda: {"passed": True, "cycle_ref": "gate-cycle-x"},
                gate_key=b"test-gate-key", integration_version="1", api=BrokerFakeAPI(), now_fn=lambda: NOW + 1,
            )
            _p1 = patch("manager.dot_research_visual_broker.data.search_snapshot", return_value=SNAPSHOT_FIXTURE)
            _p2 = patch("manager.dot_research_visual_broker.store_mod.run", return_value={"versions": VERSIONS_FIXTURE})
            _p1.start(); _p2.start()
            self.addCleanup(_p1.stop); self.addCleanup(_p2.stop)
            broker_server = make_server(broker, "broker-token", port=0)
            broker_port = broker_server.server_address[1]
            threading.Thread(target=broker_server.serve_forever, daemon=True).start()
            config = VisualMcpConfig(
                issuer=issuer, audience=aud, jwks_url="https://issuer.example.test/jwks",
                allowed_subjects=frozenset({SUBJECT}), required_scope="dotbridge:visual",
                broker_url=f"http://127.0.0.1:{broker_port}", broker_token="broker-token",
                host="127.0.0.1", port=0, resource_id=aud,
            )
            app = make_app(config, verifier=verifier)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            for _ in range(100):
                if server.started:
                    break
                _time.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/mcp"

            async def call(token):
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                async with streamablehttp_client(url, headers=headers) as (read, write, _sid):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        return await session.call_tool("image_content", {"ref": entry.handle})

            # RFC 9728 discovery + challenge on the real public identifier
            import httpx as _httpx

            meta = _httpx.get(f"http://127.0.0.1:{port}/.well-known/oauth-protected-resource/mcp", timeout=5)
            self.assertEqual(meta.status_code, 200)
            self.assertEqual(meta.json()["resource"], aud)
            challenge = _httpx.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, timeout=5)
            self.assertEqual(challenge.status_code, 401)
            self.assertIn("resource_metadata=", challenge.headers.get("www-authenticate", ""))
            self.assertIn("dotbridge:visual", challenge.headers.get("www-authenticate", ""))

            try:
                ok = asyncio.run(call(sign()))
                self.assertFalse(ok.isError)
                self.assertEqual(ok.content[0].type, "image")
                with self.assertRaises(Exception):
                    asyncio.run(call(sign(scope="dotbridge:access")))
            finally:
                broker_server.shutdown()
                server.should_exit = True
                thread.join(timeout=10)
            # broker down -> issuance denied (tool error), not a crash leak
            server2 = uvicorn.Server(uvicorn.Config(make_app(config, verifier=verifier), host="127.0.0.1", port=0, log_level="error"))
            thread2 = threading.Thread(target=server2.run, daemon=True)
            thread2.start()
            for _ in range(100):
                if server2.started:
                    break
                _time.sleep(0.05)
            port2 = server2.servers[0].sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port2}/mcp"
            try:
                down = asyncio.run(call(sign()))
                self.assertTrue(down.isError)
            finally:
                server2.should_exit = True
                thread2.join(timeout=10)



class RouterAuthTest(unittest.TestCase):
    def test_operator_only(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from manager.dot_research_visual_api import dot_research_visual_routes

        app = FastAPI()
        cat = SimpleNamespace(data=Path(self.tmp.name) if hasattr(self, "tmp") else Path(tempfile.mkdtemp()))
        dot_research_visual_routes(app, cat, object())
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/api/dot-research/visual/prepare",
            json={"grant_name": "g", "run_id": "r", "frame_ref": "f", "cycle_ref": CYCLE,
                  "task_id": TASK, "claim_no": 1, "subject": SUBJECT},
        )
        self.assertEqual(resp.status_code, 403)


if __name__ == "__main__":
    unittest.main()
