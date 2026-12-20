"""Loopback-free ASGI integration with isolated staging and real tiny PNGs."""
import asyncio
import hashlib
import io
import secrets
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from .journal import Conflict, Journal, initialize
from .manifest import Memory, Original
from .prepare import create_prepare_app
from .receipts import Environment, verify
from .runtime import cgroup_available, check_file, runtime_challenge
from .test_preparation import spec_for


class LimitsTest(unittest.TestCase):
    def test_temporary_file_identity(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (root / "expected").open("xb") as stream:
            check_file(root, stream, root / "expected")
            (root / "other").touch()
            with self.assertRaises(ValueError):
                check_file(root, stream, root / "other")
            with patch("wdv3_server.runtime.directory_identity", return_value=(-1, 2, None)), \
                    self.assertRaises(ValueError):
                check_file(root, stream)

    def test_cgroup_and_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "worker").mkdir()
            membership = root / "membership"
            membership.write_text("0::/worker\n")
            for path, cap in ((root, "1000"), (root / "worker", "max")):
                (path / "memory.max").write_text(cap)
                (path / "memory.current").write_text("930")
            self.assertEqual(cgroup_available(4000, root, membership), 70)
            self.assertEqual(cgroup_available(50, root, membership), 50)
            (root / "worker/memory.max").write_text("940")
            self.assertEqual(cgroup_available(4000, root, membership), 10)
            (root / "worker/memory.current").unlink()
            with self.assertRaises(OSError):
                cgroup_available(4000, root, membership)

    def test_runtime(self):
        env = Environment("operator", "unit ssh-ed25519 YWJj", 8189, "1" * 32, "2" * 64)
        challenge = runtime_challenge("a" * 32, env, "b" * 64)
        self.assertEqual(challenge.node_sha256, hashlib.sha256(b"operator@unit ssh-ed25519 YWJj:8189").hexdigest())
        self.assertNotEqual(challenge.code_sha256, challenge.versions_sha256)
        changed = Environment("operator", env.host_pin, 8189, env.boot_id, "3" * 64)
        self.assertNotEqual(challenge.commitment, runtime_challenge("a" * 32, changed, "b" * 64).commitment)

    def test_upload_deadline(self):
        from starlette.exceptions import HTTPException
        from starlette.requests import Request
        from .uploads import Uploads

        entry = Original("a" * 32, "1" * 64, 3, "png", 1, 1)
        spec = spec_for((entry,))
        with tempfile.TemporaryDirectory() as tmp:
            store = Uploads(Path(tmp) / "inputs", spec, lambda: Memory(2 << 30, 0), timeout=.01)

            async def no_data():
                await asyncio.Future()

            request = Request(dict(type="http", headers=[(b"x-plan-sha256", spec.plan.sha256.encode()),
                                                        (b"content-length", b"3")]), no_data)
            with self.assertRaises(HTTPException) as error:
                asyncio.run(store.put(entry.ref, request))
            self.assertEqual(error.exception.status_code, 408)
            self.assertEqual(list(store.path.iterdir()), [])


class UploadTest(unittest.TestCase):
    def test_cancel_cleanup_error_keeps_witness_and_retries_scrub(self):
        from .uploads import Uploads

        entry = Original("a" * 32, hashlib.sha256(b"png").hexdigest(), 3, "png", 1, 1)
        spec = spec_for((entry,))
        plan = spec.plan
        grant = dict(protocol=plan.protocol, session_id=plan.session_id, generation=1,
                     role="prepare", plans=[plan.sha256])
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "jobs.db"
        jid = initialize(path, (plan,), grant)
        store = Uploads(root / "inputs", spec, lambda: Memory(2 << 30, 0))

        def create():
            return Journal(path, jid, (plan,), grant, self.fail, self.fail, staging=store)

        journal = create()
        target = store.path / entry.ref
        with patch.object(journal, "_work", return_value=None), journal.serve():
            target.write_bytes(b"png")
            job = journal.submit("c" * 32, plan.request(jid))["job_id"]
            with patch.object(Path, "unlink", side_effect=OSError), self.assertRaises(RuntimeError):
                journal.read(job, cancel=True)
        self.assertTrue(target.exists())
        for _ in range(2):
            with self.assertRaises(RuntimeError), create().serve():
                self.fail("inconsistent journal started")
            self.assertFalse(target.exists())
            self.assertTrue(store.closed)

    def test_replaced_directory_and_foreign_temp_before_body(self):
        from starlette.requests import Request
        from .uploads import Uploads

        entry = Original("a" * 32, "1" * 64, 3, "png", 1, 1)
        spec = spec_for((entry,))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = Uploads(root / "inputs", spec, lambda: Memory(2 << 30, 0))
        request = Request(dict(type="http", headers=[(b"x-plan-sha256", spec.plan.sha256.encode()),
                                                    (b"content-length", b"3")]), self.fail)
        with patch("wdv3_server.uploads.check_file", side_effect=ValueError), self.assertRaises(ValueError):
            asyncio.run(store.put(entry.ref, request))
        self.assertFalse(list(store.path.iterdir()))
        with patch("wdv3_server.runtime.directory_identity", side_effect=[(1, 2, 3), (1, 3, 4)]), \
                self.assertRaises(ValueError):
            asyncio.run(store.put(entry.ref, request))
        store.path.rename(root / "old")
        store.path.mkdir(mode=0o700)
        with self.assertRaises(ValueError):
            asyncio.run(store.put(entry.ref, request))

    def test_freeze_cancel_and_crash(self):
        from .uploads import Uploads

        entry = Original("a" * 32, hashlib.sha256(b"png").hexdigest(), 3, "png", 1, 1)
        spec = spec_for((entry,))
        plan = spec.plan
        grant = dict(protocol=plan.protocol, session_id=plan.session_id, generation=1,
                     role="prepare", plans=[plan.sha256])
        for crash in (True, False):
            root = Path(self.enterContext(tempfile.TemporaryDirectory()))
            path = root / "jobs.db"
            jid = initialize(path, (plan,), grant)
            store = Uploads(root / "inputs", spec, lambda: Memory(2 << 30, 0))
            journal = Journal(path, jid, (plan,), grant, self.fail, self.fail, staging=store)
            key = "a" * 32
            with patch.object(journal, "_work", return_value=None), journal.serve():
                with self.assertRaises(Conflict):
                    journal.submit(key, plan.request(jid))
                (store.path / entry.ref).write_bytes(b"png")
                with store.lock, self.assertRaises(Conflict):
                    journal.submit(key, plan.request(jid))
                job = journal.submit(key, plan.request(jid))["job_id"]
                self.assertTrue(store.closed)
                if crash:
                    with journal.transaction() as db:
                        journal._consume(job)
                        db.execute("UPDATE jobs SET state='running'")
                    journal.broken = True  # skip graceful cleanup
                else:
                    self.assertEqual(journal.read(job, cancel=True)["state"], "cancelled")
                    self.assertFalse(list(store.path.iterdir()))
            (store.path / "corrupt.partial").write_bytes(b"x")
            recovered = Uploads(store.path, spec, lambda: Memory(2 << 30, 0))
            restarted = Journal(path, jid, (plan,), grant, self.fail, self.fail, staging=recovered)
            with restarted.serve():
                self.assertEqual(restarted.read(job)["state"], "unknown" if crash else "cancelled")
                self.assertTrue(recovered.closed)
                self.assertFalse(list(store.path.iterdir()))

    def test_put_then_real_prepare(self):
        from fastapi.testclient import TestClient
        from PIL import Image

        with Image.new("RGB", (4, 3), "red") as image, io.BytesIO() as raw:
            image.save(raw, "PNG")
            body = raw.getvalue()
        entry = Original("a" * 32, hashlib.sha256(body).hexdigest(), len(body), "png", 4, 3)
        spec = spec_for((entry,))
        key = secrets.token_bytes(32)
        token = secrets.token_hex(32)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "jobs.db"
        plan = spec.plan
        grants = dict(protocol=plan.protocol, session_id=plan.session_id, generation=1,
                      role="prepare", plans=[plan.sha256])
        journal = initialize(path, (plan,), grants)
        app = create_prepare_app(spec=spec, key=key, runtime=spec.challenge, available=lambda: Memory(2 << 30, 0),
                                 path=path, token=token, journal_id=journal, grants=grants)
        upload = "/v1/inputs/" + entry.ref
        headers = {"X-Plan-SHA256": plan.sha256}
        directory = path.parent / f"{plan.sha256}.inputs"
        with TestClient(app, headers={"Authorization": "Bearer " + token}) as client:
            self.assertEqual(client.put(upload, headers={**headers, "Authorization": "wrong"}, content=body).status_code, 401)
            self.assertEqual(client.put(upload, headers={"X-Plan-SHA256": "b" * 64}, content=body).status_code, 403)
            self.assertEqual(client.put(upload + "x", headers=headers, content=body).status_code, 403)
            self.assertEqual(client.put(upload, headers=headers, content=body[:-1]).status_code, 413)
            with patch("wdv3_server.uploads.check_space", side_effect=OSError):
                self.assertEqual(client.put(upload, headers=headers, content=body).status_code, 503)
            self.assertEqual(list(directory.iterdir()), [])
            for _ in range(2):
                response = client.put(upload, headers=headers, content=body)
                self.assertEqual(response.status_code, 204)
                self.assertEqual(response.content, b"")
            self.assertEqual(client.put(upload, headers=headers, content=b"z" * len(body)).status_code, 400)
            self.assertEqual((directory / entry.ref).read_bytes(), body)
            ack = client.post("/v1/jobs", json=plan.request(journal), headers={"Idempotency-Key": "c" * 32})
            url = "/v1/jobs/" + ack.json()["job_id"]
            deadline = time.monotonic() + 3
            while client.get(url).json()["state"] in ("queued", "running"):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            result = client.get(url + "/result").json()["result"]
            self.assertEqual(verify(spec, result, key), result)
            self.assertEqual(list(directory.iterdir()), [])
            self.assertEqual(client.put(upload, headers=headers, content=body).status_code, 409)
        with TestClient(app, headers={"Authorization": "Bearer " + token}) as restarted:
            self.assertEqual(restarted.put(upload, headers=headers, content=body).status_code, 409)
