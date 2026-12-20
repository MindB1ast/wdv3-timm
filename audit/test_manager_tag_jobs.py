"""Ordinary tagging with real Manager authorization and an in-process fake engine."""

import json
import sys
import threading
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from audit.test_optimizer_store import versions
from manager.api import create_app
from manager.catalog import Catalog
from manager.tag_jobs import TagPaused, TagRejected


URL = "http://127.0.0.1"
PATH = "/api/tag-jobs"
OPERATOR = "o" * 40
AGENT = "a" * 40


def headers(token):
    return {"Authorization": "Bearer " + token, "Origin": URL}


class TagJobsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "images"
        root.mkdir()
        self.txt = root / "frame.txt"
        self.txt.write_bytes(b"original")
        Image.new("RGB", (4, 6)).save(root / "frame.png")
        self.cat = Catalog(Path(tmp.name) / "data")
        self.cat.scan(self.cat.register(root))
        with self.cat.open() as db:
            row = db.execute("SELECT id, stamp, head FROM images").fetchone()
            self.item = {"id": row["id"], "stamp": row["stamp"]}
            self.head = row["head"]
        self.body = dict(id="a" * 32, mode="local", device="cpu", profile="ready", items=[self.item])
        self.results = [dict(id=self.item["id"], caption="new")]
        self.profiles = [{"id": "ready", "name": "Ready"}]
        self.engine = SimpleNamespace(profiles=Mock(return_value=self.profiles),
                                      reconcile=Mock(return_value="unknown"),
                                      execute=Mock(return_value=self.results))
        fake = patch.dict(sys.modules, {"manager.tag_execution": self.engine})
        fake.start()
        self.addCleanup(fake.stop)
        self.config = self.cat.data / "optimizer-access.json"
        grant = dict(token_sha256=sha256(AGENT.encode()).hexdigest(), split_id="1" * 32,
                     versions=versions(), pod_only=True)
        self.config.write_text(json.dumps(dict(schema_version=1, grants={"agent": grant},
                                              operator_token_sha256=sha256(OPERATOR.encode()).hexdigest())))

    def client(self):
        return TestClient(create_app(self.cat.data), base_url=URL, headers=headers(OPERATOR))

    def wait(self, client, uid):
        worker = client.app.state.tag_jobs.worker
        worker.join(5)
        self.assertFalse(worker.is_alive())
        return client.get(f"{PATH}/{uid}").json()

    def test_operator_only(self):
        with self.client() as client:
            for token in (AGENT, "x" * 40):
                for method, suffix in (("GET", ""), ("POST", ""), ("GET", "/x"), ("POST", "/x/cancel"),
                                       ("POST", f"/{self.body['id']}/reconcile")):
                    response = client.request(method, PATH + suffix, headers=headers(token), json=self.body)
                    self.assertEqual(response.status_code, 403)
        self.config.unlink()
        with TestClient(create_app(self.cat.data), base_url=URL) as client:
            self.assertEqual(client.get(PATH).status_code, 403)
        self.engine.profiles.assert_not_called()
        self.engine.execute.assert_not_called()

    def test_standalone_session_is_scoped_and_expires_on_restart(self):
        self.config.unlink()
        key = self.cat.data / "tag-operator.sha256"
        key.write_text(sha256(OPERATOR.encode()).hexdigest(), encoding="ascii")
        login = "/api/tag-operator/session"
        with TestClient(create_app(self.cat.data), base_url=URL) as client:
            self.assertEqual(client.get(PATH).status_code, 403)
            self.assertEqual(client.post(login, data={"token": OPERATOR}).status_code, 403)
            client.headers["Origin"] = URL
            self.assertEqual(client.post(login, data={"token": AGENT}).status_code, 403)
            response = client.post(login, data={"token": OPERATOR}, follow_redirects=False)
            self.assertEqual(response.status_code, 303)
            cookie = response.headers["set-cookie"]
            self.assertIn("HttpOnly", cookie)
            self.assertIn("Path=/api/tag-jobs", cookie)
            self.assertNotIn(OPERATOR, cookie)
            session = client.cookies["wdv3_tag_operator"]
            self.assertEqual(client.get(PATH).headers["cache-control"], "no-store")
            self.assertEqual(client.get(PATH, headers=headers(AGENT)).status_code, 403)
            client.post(PATH, json=self.body).raise_for_status()
            self.assertEqual(self.wait(client, self.body["id"])["state"], "completed")
        with TestClient(create_app(self.cat.data), base_url=URL) as client:
            client.cookies.set("wdv3_tag_operator", session)
            self.assertEqual(client.get(PATH).status_code, 403)

    def test_standalone_key_cannot_replace_optimizer_login(self):
        (self.cat.data / "tag-operator.sha256").write_text(sha256(AGENT.encode()).hexdigest())
        with TestClient(create_app(self.cat.data), base_url=URL, headers={"Origin": URL}) as client:
            self.assertEqual(client.post("/api/tag-operator/session", data={"token": AGENT}).status_code, 403)
            self.assertEqual(client.get(PATH).status_code, 403)

    def test_protected_split_requires_distinct_verified_pixels(self):
        with self.client() as client:
            with self.cat.open(True) as db:
                db.execute("INSERT INTO optimizer_snapshots(digest,body) VALUES('s','{}')")
                db.execute("""INSERT INTO optimizer_split_frames
                    (split,ref,frame_id,group_key,part,image_sha256,frame_body)
                    VALUES('part','ref','other','group','closed',?,?)""",
                           ("c" * 64, json.dumps({"pixel_sha256": "d" * 64})))
                db.execute("""INSERT INTO optimizer_splits
                    (id,source_digest,closed_snapshot,manifest_digest,body,author)
                    VALUES('part','s','s','m','{}','operator')""")
            self.assertEqual(client.post(PATH, json=self.body).status_code, 403)
            self.assertIsNone(client.get(PATH).json()["current"])
            self.engine.execute.assert_not_called()
            with self.cat.open(True) as db:
                db.execute("INSERT INTO optimizer_verified_pixels SELECT digest,? FROM images", ("e" * 64,))
            client.post(PATH, json=self.body).raise_for_status()
            self.assertEqual(self.wait(client, self.body["id"])["state"], "completed")

    def test_reject_untrusted_inputs_and_closed_content(self):
        with self.client() as client:
            missing = self.body.copy()
            del missing["id"]
            self.assertEqual(client.post(PATH, json=missing).status_code, 422)
            invalid = client.post(PATH, json=dict(self.body, id="secret/path"))
            self.assertEqual(invalid.status_code, 422)
            self.assertNotIn("secret/path", invalid.text)
            for change in (dict(mode="remote"), dict(mode="pod"), dict(profile="missing"),
                           dict(path="file.png"), dict(items=[]), dict(items=[self.item] * 2),
                           dict(items=[dict(self.item, stamp=0)]), dict(items=[dict(self.item, id=True)]),
                           dict(items=[dict(self.item, url="https://invalid/")])):
                response = client.post(PATH, json=self.body | change)
                self.assertIn(response.status_code, (409, 422), change)
            with self.cat.open(True) as db:
                db.execute("INSERT INTO optimizer_snapshots(digest,body) VALUES('s','{}')")
                db.execute("""INSERT INTO optimizer_split_frames
                    (split,ref,frame_id,group_key,part,image_sha256,frame_body)
                    SELECT 'part','ref','other','group','closed',digest,'{}' FROM images""")
                db.execute("""INSERT INTO optimizer_splits
                    (id,source_digest,closed_snapshot,manifest_digest,body,author)
                    VALUES('part','s','s','m','{}','operator')""")
            self.assertEqual(client.post(PATH, json=self.body).status_code, 403)
            self.assertIsNone(client.get(PATH).json()["current"])
        self.engine.execute.assert_not_called()

    def test_placements_history_and_no_edits(self):
        with self.client() as client:
            self.assertEqual(client.get(PATH).json(), dict(profiles=self.profiles, current=None))
            history = []
            for mode, device in (("local", "cpu"), ("remote", "cuda"), ("local", "cuda")):
                body = dict(self.body, id=f"{len(history):032x}", mode=mode, device=device)
                uid = client.post(PATH, json=body).json()["id"]
                result = self.wait(client, uid)
                self.assertEqual(self.engine.execute.call_args.args[1], body)
                self.assertTrue(result["terminal"])
                self.assertEqual((result["completed"], result["total"]), (1, 1))
                self.assertEqual(result["results"], self.results)
                history.append(result)
        with self.client() as client:
            self.assertEqual(client.get(PATH).json()["current"], history[-1])
            for job in history:
                self.assertEqual(client.get(f"{PATH}/{job['id']}").json(), job)
        self.assertEqual(self.txt.read_bytes(), b"original")
        with self.cat.open() as db:
            row = db.execute("SELECT head,stamp FROM images").fetchone()
            self.assertEqual(tuple(row), (self.head, self.item["stamp"]))

    def completed_job(self, client):
        client.post(PATH, json=self.body).raise_for_status()
        job = self.wait(client, self.body["id"])
        self.assertEqual(job["results"], self.results)
        return job

    def assert_hidden(self, client):
        path = f"{PATH}/{self.body['id']}"
        for job in (client.get(path).json(), client.get(PATH).json()["current"],
                    client.post(PATH, json=self.body).json(), client.post(path + "/reconcile").json(),
                    client.post(path + "/cancel").json()):
            self.assertEqual(job["state"], "completed")
            self.assertEqual(job["results"], [{"id": self.item["id"], "caption": "Подпись недоступна"}])
        self.engine.execute.assert_called_once()

    def protect_frame(self, part, *, same_image=False, same_pixels=True):
        with self.cat.open(True) as db:
            digest = db.execute("SELECT digest FROM images WHERE id=?", (self.item["id"],)).fetchone()[0]
            db.execute("INSERT INTO optimizer_snapshots(digest,body) VALUES('s','{}')")
            db.execute("INSERT INTO optimizer_verified_pixels VALUES(?,?)",
                       (digest, "d" * 64 if same_pixels else "e" * 64))
            db.execute("""INSERT INTO optimizer_split_frames
                (split,ref,frame_id,group_key,part,image_sha256,frame_body)
                VALUES('part','ref','other','group',?,?,?)""",
                       (part, digest if same_image else "c" * 64, json.dumps({"pixel_sha256": "d" * 64})))
            db.execute("""INSERT INTO optimizer_splits
                (id,source_digest,closed_snapshot,manifest_digest,body,author)
                VALUES('part','s','s','m','{}','operator')""")

    def test_search_image_sha_alone_denied_before_dispatch(self):
        # Deliberately use a distinct verified pixel hash to isolate the file SHA check.
        self.protect_frame("search", same_image=True, same_pixels=False)
        with self.client() as client:
            self.assertEqual(client.post(PATH, json=self.body).status_code, 403)
            self.assertIsNone(client.get(PATH).json()["current"])
            self.engine.execute.assert_not_called()

    def test_search_pixel_duplicate_denied_before_dispatch(self):
        self.protect_frame("search")
        with self.client() as client:
            self.assertEqual(client.post(PATH, json=self.body).status_code, 403)
            self.assertIsNone(client.get(PATH).json()["current"])
            self.engine.execute.assert_not_called()

    def test_analysis_pixel_duplicate_denied_before_dispatch(self):
        self.protect_frame("analysis")
        with self.client() as client:
            self.assertEqual(client.post(PATH, json=self.body).status_code, 403)
            self.assertIsNone(client.get(PATH).json()["current"])
            self.engine.execute.assert_not_called()

    def test_verified_frame_outside_search_split_can_be_tagged(self):
        self.protect_frame("search", same_pixels=False)
        with self.client() as client:
            self.completed_job(client)

    def test_search_pixel_duplicate_after_completion_redacts_all_views(self):
        with self.client() as client:
            self.completed_job(client)
            self.protect_frame("search")
            self.assert_hidden(client)

    def test_search_sealed_during_file_check_redacts_first_response(self):
        from manager.tag_jobs import file_digest

        def seal_after_hash(path):
            digest = file_digest(path)
            self.protect_frame("search", same_image=True)
            return digest

        with self.client() as client:
            self.completed_job(client)
            with patch("manager.tag_jobs.file_digest", side_effect=seal_after_hash) as check:
                job = client.get(f"{PATH}/{self.body['id']}").json()
            check.assert_called_once()
            self.assertEqual(job["results"], [{"id": self.item["id"], "caption": "Подпись недоступна"}])

    def test_closed_after_completion_redacts_all_views(self):
        with self.client() as client:
            self.completed_job(client)
            self.protect_frame("closed")
            self.assert_hidden(client)
            self.engine.reconcile.assert_not_called()

    def test_changed_source_and_unconfirmed_version_redact_history(self):
        with self.client() as client:
            job = self.completed_job(client)
            image = self.txt.with_suffix(".png")
            source = image.read_bytes()
            image.write_bytes(b"replaced without rescan")
            self.assert_hidden(client)
            image.write_bytes(source)
            self.assertEqual(client.get(PATH).json()["current"], job)
            with self.cat.open(True) as db:
                db.execute("UPDATE images SET stamp=stamp+1")
            self.assert_hidden(client)

    def test_rotated_operator_cannot_read_previous_captions(self):
        replacement = "z" * 40
        with self.client() as client:
            self.completed_job(client)
            config = json.loads(self.config.read_bytes())
            config["operator_token_sha256"] = sha256(replacement.encode()).hexdigest()
            self.config.write_text(json.dumps(config))
            self.assertEqual(client.get(PATH).status_code, 403)
        with TestClient(create_app(self.cat.data), base_url=URL, headers=headers(replacement)) as client:
            self.assert_hidden(client)

    def test_reconcile_cannot_publish_after_change_during_io(self):
        def late_reply(catalog, job):
            with catalog.open(True) as db:
                db.execute("UPDATE images SET present=0")
            return self.results

        self.engine.execute.side_effect = TimeoutError()
        self.engine.reconcile.side_effect = late_reply
        with self.client() as client:
            uid = self.body["id"]
            client.post(PATH, json=self.body).raise_for_status()
            self.assertEqual(self.wait(client, uid)["state"], "unknown")
            job = client.post(f"{PATH}/{uid}/reconcile").json()
            self.assertEqual(job["results"][0]["caption"], "Подпись недоступна")
            self.assert_hidden(client)
        self.engine.reconcile.assert_called_once()

    def test_lost_response_concurrent_retry_and_restart(self):
        uid = self.body["id"]
        with self.client() as client, ThreadPoolExecutor(2) as pool:
            self.assertEqual(client.get(f"{PATH}/{uid}").status_code, 404)
            attempts = [pool.submit(client.post, PATH, json=self.body) for _ in range(2)]
            for attempt in attempts:
                self.assertEqual(attempt.result().json()["id"], uid)
            saved = self.wait(client, uid)
            self.assertEqual(saved["state"], "completed")
        self.engine.profiles.side_effect = OSError("private path")
        with self.client() as client:
            self.assertEqual(client.get(f"{PATH}/{uid}").json(), saved)
            self.assertEqual(client.post(PATH, json=self.body).json(), saved)
            changed = dict(self.body, device="cuda")
            self.assertEqual(client.post(PATH, json=changed).status_code, 409)
            self.assertEqual(client.get(PATH).json(), dict(profiles=[], current=saved))
        self.engine.execute.assert_called_once()

    def test_reconcile_absent_permanently_fences_only_that_id(self):
        uid = self.body["id"]
        path = f"{PATH}/{uid}/reconcile"
        absent = {"absent": True, "id": uid}
        with self.client() as client:
            self.assertEqual(client.post(f"{PATH}/invalid/reconcile").status_code, 422)
            self.assertEqual(client.post(path).json(), absent)
            self.assertEqual(client.post(PATH, json=self.body).status_code, 409)
            self.assertIsNone(client.get(PATH).json()["current"])
        with self.client() as client:
            self.assertEqual(client.post(path).json(), absent)
            self.assertEqual(client.post(PATH, json=dict(self.body, device="cuda")).status_code, 409)
            self.engine.execute.assert_not_called()
            other = dict(self.body, id="b" * 32)
            client.post(PATH, json=other).raise_for_status()
            saved = self.wait(client, other["id"])
            self.assertEqual(client.post(f"{PATH}/{other['id']}/reconcile").json(), saved)
            self.assertEqual(client.post(path).json(), absent)
            self.assertEqual(client.get(PATH).json()["current"], saved)
        self.engine.execute.assert_called_once()

    def test_reconcile_racing_registration_has_one_winner(self):
        uid = self.body["id"]
        with self.client() as client, ThreadPoolExecutor(2) as pool:
            start = pool.submit(client.post, PATH, json=self.body)
            reconcile = pool.submit(client.post, f"{PATH}/{uid}/reconcile")
            result = reconcile.result().json()
            if result.get("absent"):
                self.assertEqual(result, {"absent": True, "id": uid})
                self.assertEqual(start.result().status_code, 409)
                self.engine.execute.assert_not_called()
            else:
                self.assertEqual(result["id"], uid)
                self.assertEqual(start.result().status_code, 200)
                self.assertEqual(self.wait(client, uid)["state"], "completed")
                self.engine.execute.assert_called_once()

    def test_reconcile_read_error_is_not_absence(self):
        with self.client() as client:
            with self.cat.open(True) as db:
                db.execute("ALTER TABLE tag_jobs RENAME TO inaccessible_jobs")
            response = client.post(f"{PATH}/{self.body['id']}/reconcile")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("absent", response.json())
            with self.cat.open() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM tag_job_tombstones").fetchone())

    def test_pause_codes_are_exact(self):
        for code in ("", "Memory", " memory", "cuda", "cuda_unavailable\n", "unknown", None, []):
            with self.subTest(code=code), self.assertRaises(ValueError):
                TagPaused(code)

    def test_resource_stop_requires_explicit_cancel_and_never_redispatches(self):
        reasons = [("low_ram", "paused_memory"), ("memory", "paused_memory"),
                   ("cuda_unavailable", "paused_cuda")]
        history = []
        for i, (code, state) in enumerate(reasons):
            uid = f"{i:032x}"
            body = dict(self.body, id=uid, device="cuda")
            path = f"{PATH}/{uid}"

            def pause(catalog, job, progress, cancelled, reason=code):
                progress(1)
                raise TagPaused(reason)

            self.engine.execute.side_effect = pause
            with self.client() as client:
                client.post(PATH, json=body).raise_for_status()
                job = self.wait(client, uid)
                self.assertEqual(job["state"], state)
                self.assertFalse(job["terminal"])
                self.assertEqual(job["completed"], 1)
                self.assertEqual(job["results"], [])
            with self.client() as client:
                self.assertEqual(client.get(PATH).json()["current"], job)
                self.assertEqual(client.post(PATH, json=body).json(), job)
                self.assertEqual(client.post(path + "/reconcile").json(), job)
                for other in (self.body, dict(self.body, mode="remote", device="cuda")):
                    self.assertEqual(client.post(PATH, json=other).status_code, 409)
                cancelled = client.post(path + "/cancel").json()
                self.assertEqual(cancelled["state"], "cancelled")
                self.assertTrue(cancelled["terminal"])
                self.assertEqual(cancelled["completed"], 1)
                self.assertEqual(client.post(path + "/cancel").json(), cancelled)
                self.assertEqual(client.post(PATH, json=body).json(), cancelled)
                history.append(cancelled)
                for prior in history:
                    self.assertEqual(client.get(f"{PATH}/{prior['id']}").json(), prior)
            self.assertEqual(self.engine.execute.call_count, i + 1)
            self.engine.reconcile.assert_not_called()
        with self.cat.open() as db:
            codes = [row[0] for row in db.execute("SELECT code FROM tag_job_pauses ORDER BY id")]
            self.assertEqual(codes, [code for code, _ in reasons])

    def test_late_pause_confirms_pending_cancel_without_second_request(self):
        ready, release = threading.Event(), threading.Event()

        def late_pause(catalog, job, progress, cancelled):
            progress(1)
            ready.set()
            if not release.wait(5) or not cancelled():
                raise TimeoutError
            raise TagPaused("low_ram")

        self.engine.execute.side_effect = late_pause
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            try:
                self.assertTrue(ready.wait(5))
                pending = client.post(f"{PATH}/{uid}/cancel").json()
                self.assertEqual(pending["state"], "cancelling")
            finally:
                release.set()
            saved = self.wait(client, uid)
            self.assertEqual(saved["state"], "cancelled")
            self.assertTrue(saved["terminal"])
            self.assertEqual(saved["completed"], 1)
            self.assertEqual(client.post(PATH, json=self.body).json(), saved)
        with self.cat.open() as db:
            reason = db.execute("SELECT code FROM tag_job_pauses WHERE id=?", (uid,)).fetchone()
            self.assertEqual(reason[0], "low_ram")
        self.engine.execute.assert_called_once()

    def test_unknown_takes_precedence_over_late_resource_stop(self):
        def late_pause(catalog, job, progress, cancelled):
            with catalog.open(True) as db:
                db.execute("UPDATE tag_jobs SET state='unknown' WHERE id=?", (job["id"],))
            raise TagPaused("memory")

        self.engine.execute.side_effect = late_pause
        self.engine.reconcile.side_effect = TimeoutError("low_ram")
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            job = self.wait(client, uid)
            self.assertEqual(job["state"], "unknown")
            self.assertEqual(client.post(f"{PATH}/{uid}/reconcile").json(), job)
            self.assertEqual(client.post(f"{PATH}/{uid}/cancel").json(), job)
            self.assertEqual(client.post(PATH, json=dict(self.body, id="f" * 32)).status_code, 409)
        with self.cat.open() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM tag_job_pauses").fetchone())
        self.engine.execute.assert_called_once()

    def test_reconciled_pause_preserves_progress_and_blocks_until_cancel(self):
        def disconnected(catalog, job, progress, cancelled):
            progress(1)
            raise TimeoutError

        self.engine.execute.side_effect = disconnected
        reasons = [("low_ram", "paused_memory"), ("memory", "paused_memory"),
                   ("cuda_unavailable", "paused_cuda")]
        with self.client() as client:
            for i, (code, state) in enumerate(reasons):
                uid = f"{i:032x}"
                body = dict(self.body, id=uid, device="cuda")
                path = f"{PATH}/{uid}"
                client.post(PATH, json=body).raise_for_status()
                self.assertEqual(self.wait(client, uid)["state"], "unknown")
                self.engine.reconcile.side_effect = TagPaused(code)
                paused = client.post(path + "/reconcile").json()
                self.assertEqual(paused["state"], state)
                self.assertFalse(paused["terminal"])
                self.assertEqual(paused["completed"], 1)
                self.assertEqual(client.post(path + "/reconcile").json(), paused)
                self.assertEqual(client.post(PATH, json=body).json(), paused)
                self.assertEqual(client.post(PATH, json=self.body).status_code, 409)
                self.assertEqual(client.post(path + "/cancel").json()["state"], "cancelled")
                with self.cat.open() as db:
                    saved = db.execute("SELECT code FROM tag_job_pauses WHERE id=?", (uid,)).fetchone()
                    self.assertEqual(saved[0], code)
        self.assertEqual(self.engine.execute.call_count, len(reasons))
        self.assertEqual(self.engine.reconcile.call_count, len(reasons))

    def test_reconciled_pause_loses_cas_to_concurrent_confirmation(self):
        def late_pause(catalog, job):
            with catalog.open(True) as db:
                db.execute("UPDATE tag_jobs SET state='failed' WHERE id=?", (job["id"],))
            raise TagPaused("memory")

        self.engine.execute.side_effect = TimeoutError()
        self.engine.reconcile.side_effect = late_pause
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            self.assertEqual(self.wait(client, uid)["state"], "unknown")
            saved = client.post(f"{PATH}/{uid}/reconcile").json()
            self.assertEqual(saved["state"], "failed")
        with self.cat.open() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM tag_job_pauses").fetchone())

    def test_cancel_requires_acknowledgement(self):
        ready, release = threading.Event(), threading.Event()

        def execute(catalog, job, progress, cancelled):
            progress(1)
            ready.set()
            if release.wait(5) and cancelled():
                raise CancelledError
            raise TimeoutError

        self.engine.execute.side_effect = execute
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(client.post(PATH, json=self.body).json()["id"], uid)
                other = dict(self.body, id="b" * 32)
                self.assertEqual(client.post(PATH, json=other).status_code, 409)
                pending = client.post(f"{PATH}/{uid}/cancel").json()
                self.assertFalse(pending["terminal"])
                self.assertEqual(pending["completed"], 1)
                self.assertEqual(client.post(PATH, json=dict(other, mode="remote", device="cuda")).status_code, 409)
            finally:
                release.set()
            self.assertEqual(self.wait(client, uid)["state"], "cancelled")
        self.engine.execute.assert_called_once()

    def test_worker_start_failure_returns_accepted_job(self):
        with self.client() as client:
            with patch("manager.tag_jobs.Thread") as thread:
                thread.return_value.start.side_effect = RuntimeError("private path")
                response = client.post(PATH, json=self.body)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("private path", response.text)
            self.assertEqual(response.json()["state"], "failed")
            self.assertEqual(client.post(PATH, json=self.body).json(), response.json())
        self.engine.execute.assert_not_called()

    def test_interrupted_cancel_on_startup_is_not_confirmation(self):
        with self.client():
            with self.cat.open(True) as db:
                db.execute("INSERT INTO tag_jobs(id,request,state) VALUES(?,?,'cancelling')",
                           (self.body["id"], json.dumps(self.body)))
        with self.client() as client:
            saved = client.get(f"{PATH}/{self.body['id']}").json()
            self.assertEqual(saved["state"], "unknown")
            self.assertFalse(saved["terminal"])
            self.assertEqual(client.post(PATH, json=self.body).json(), saved)
            self.assertEqual(client.post(PATH, json=dict(self.body, id="c" * 32)).status_code, 409)
        self.engine.execute.assert_not_called()

    def test_unknown_survives_restart_and_cancel(self):
        self.engine.execute.side_effect = TimeoutError("private path")
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            job = self.wait(client, uid)
            self.assertEqual(job["state"], "unknown")
            self.assertFalse(job["terminal"])
            self.assertNotIn("private path", str(job))
        with self.client() as client:
            self.assertEqual(client.post(f"{PATH}/{uid}/cancel").json(), job)
            self.assertEqual(client.post(f"{PATH}/{uid}/reconcile").json(), job)
            self.assertEqual(client.post(PATH, json=self.body).json(), job)
            other = dict(self.body, id="b" * 32)
            self.assertEqual(client.post(PATH, json=other).status_code, 409)
            self.assertEqual(client.post(PATH, json=dict(other, mode="remote", device="cuda")).status_code, 409)
        self.engine.execute.assert_called_once()

    def test_explicit_reconcile_imports_only_complete_result_without_new_execution(self):
        self.engine.execute.side_effect = TimeoutError()
        self.engine.reconcile.side_effect = [
            OSError("private path"), [{"id": 999, "caption": "wrong"}], "completed", self.results,
        ]
        uid = self.body["id"]
        path = f"{PATH}/{uid}/reconcile"
        with self.client() as client:
            client.post(PATH, json=self.body).raise_for_status()
            unknown = self.wait(client, uid)
            self.engine.reconcile.assert_not_called()
            for _ in range(3):
                self.assertEqual(client.post(path).json(), unknown)
            saved = client.post(path).json()
            self.assertEqual(saved["state"], "completed")
            self.assertEqual(saved["results"], self.results)
            self.assertEqual(saved["completed"], 1)
            self.assertEqual(client.post(path).json(), saved)
            self.assertEqual(self.engine.reconcile.call_count, 4)
            self.assertEqual(self.engine.reconcile.call_args.args[1], self.body)
        self.engine.execute.assert_called_once()

    def test_reconcile_confirmed_stop_unlocks_new_id(self):
        self.engine.execute.side_effect = TimeoutError()
        with self.client() as client:
            for uid, state in (("a" * 32, "cancelled"), ("b" * 32, "failed")):
                client.post(PATH, json=dict(self.body, id=uid)).raise_for_status()
                self.assertEqual(self.wait(client, uid)["state"], "unknown")
                self.engine.reconcile.return_value = state
                saved = client.post(f"{PATH}/{uid}/reconcile").json()
                self.assertTrue(saved["terminal"])
                self.assertEqual(saved["state"], state)

    def test_reconcile_releases_db_and_preserves_concurrent_confirmation(self):
        def late_reply(catalog, job):
            with catalog.open() as db:
                db.execute("PRAGMA busy_timeout=0")
                db.execute("BEGIN IMMEDIATE")
                db.execute("UPDATE tag_jobs SET state='cancelled' WHERE id=?", (job["id"],))
            return self.results

        self.engine.execute.side_effect = TimeoutError()
        self.engine.reconcile.side_effect = late_reply
        uid = self.body["id"]
        with self.client() as client:
            client.post(PATH, json=self.body).raise_for_status()
            self.assertEqual(self.wait(client, uid)["state"], "unknown")
            saved = client.post(f"{PATH}/{uid}/reconcile").json()
            self.assertEqual(saved["state"], "cancelled")
            self.assertEqual(saved["results"], [])

    def test_rejection_allows_retry_but_wrong_result_does_not(self):
        self.engine.execute.side_effect = [TagRejected("private path"), [{"id": 999, "caption": "wrong"}]]
        with self.client() as client:
            uid = client.post(PATH, json=self.body).json()["id"]
            failed = self.wait(client, uid)
            self.assertEqual(failed["state"], "failed")
            self.assertNotIn("private path", str(failed))
            uid = client.post(PATH, json=dict(self.body, id="b" * 32)).json()["id"]
            job = self.wait(client, uid)
            self.assertFalse(job["terminal"])
            self.assertEqual(job["results"], [])
            self.assertEqual(client.post(PATH, json=dict(self.body, id="c" * 32)).status_code, 409)
