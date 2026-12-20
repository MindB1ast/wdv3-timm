"""Synthetic catalogue and V2 wire; no subprocess, sockets, raster or model."""
from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamRefusal, REASON_RESERVE, REASON_TELEMETRY
from audit.test_pod_archive import counters, full_row
from manager import pod_client, tag_execution as engine
from manager.catalog import Catalog
from manager.optimizer_contract import validate_profile
from manager.optimizer_data import AccessDenied
from manager.pod_transport import Conflict, HTTPProtocol, InputsMissing, SSHTransport
from manager.tag_jobs import Item, TagJobs, TagPaused, TagRejected, binding, check_inputs
from wdv3_server.archive_stream import V2, Writer
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.inference import Inference
from wdv3_server.inference_export import MEDIA, blocks
from wdv3_server.manifest import LIMITS, Original, schedule


class Wire(HTTPProtocol):
    node = "3" * 64
    journal = "4" * 32
    remote = "5" * 32
    offline = False
    corrupt = False
    missing = False
    lose_ack = False
    claimed = None
    diagnostic = None

    def __init__(self, path):
        self.path = path
        self.routes = []
        self.uploads = []
        self.observe = lambda method, path: None

    def start(self, config):
        entries = tuple(Original(**e) for e in config["entries"])
        profiles = (config["profile"],)
        p = Plan(PROTOCOL, config["session_id"], config["generation"], "tag", "ordinary", None,
                 tuple(e.commitment for e in entries), schedule(entries), digest(profiles), LIMITS,
                 "b"*64, profiles[0]["tagger"]["labels_sha256"])
        self.spec = Inference(p, entries, profiles)
        self.health = dict(session_id=p.session_id, generation=p.generation, journal_id=self.journal)
        return dict(**self.health, device=config["device"], pid=123, port=1234,
                    plan_sha256=p.sha256, versions_sha256=p.versions_sha256)

    def archive(self):
        with self.path.open("w", encoding="utf-8", newline="\n") as out:
            writer = Writer(out)
            writer.section("header", dict(schema=V2, **asdict(self.spec)))
            for i in range(len(self.spec.entries)):
                row = full_row(self.spec, i)
                if self.corrupt:
                    row["caption"] = "forged"
                writer.row(row)
            writer.section("end", dict(end=self.spec.plan.sha256, counters=[counters(len(self.spec.entries))]))
        data = self.path.read_bytes()
        return dict(archive=self.spec.plan.sha256, size=len(data), schema=V2,
                    sha256=hashlib.sha256(data).hexdigest())

    @contextmanager
    def response(self, method, path, headers, body, size, seconds):
        self.routes.append((method, path))
        self.observe(method, path)
        total = len(self.spec.entries)
        media = "application/json"
        status = 200
        if method == "PUT":
            self.uploads.append(b"".join(body))
            status, data = 204, b""
        elif path.endswith("/health"):
            if path == "/v1/inputs/health":
                if self.missing:
                    raise InputsMissing
                if self.claimed:
                    raise Conflict
            data = json.dumps(dict(**self.health, protocol=PROTOCOL, ready=True)).encode()
        elif path.endswith("/diagnostic"):
            payload = dict(job_id=self.remote, plan_sha256=self.spec.plan.sha256)
            payload.update(self.diagnostic)
            data = json.dumps(payload).encode()
        elif path.endswith("/result"):
            data = json.dumps(dict(job_id=self.remote, plan_sha256=self.spec.plan.sha256,
                                   result=self.archive())).encode()
        elif path.endswith("/archive"):
            media = MEDIA
            data = b"".join(blocks(self.path, self.path.stat().st_size, 0))
        else:
            if self.offline:
                raise ConnectionError
            if path == "/v1/jobs" and self.lose_ack:
                request = (headers.splitlines()[0], b"".join(body))
                if self.claimed is None:
                    self.claimed = request
                    raise ConnectionError
                if request != self.claimed:
                    raise AssertionError("different key or request")
            state = ("running" if path == "/v1/jobs" else
                     "cancelled" if path.endswith("/cancel") else
                     "failed" if self.diagnostic is not None else "completed")
            data = json.dumps(dict(job_id=self.remote, state=state, total=total,
                                   completed=total if state == "completed" else 0)).encode()
        stream = io.BytesIO(data)
        stream.status, stream.length = status, 0
        stream.getheader = lambda key: media if key == "Content-Type" else None
        yield stream


class TagExecution(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.catalog = Catalog(self.root / "manager")
        TagJobs(self.catalog)
        self.operator = self.catalog.data / "tag-operator.sha256"
        self.operator.write_text("c"*64, encoding="ascii")
        images = self.root / "images"
        images.mkdir()
        rid = self.catalog.register(images)
        self.source = images / "private.png"
        self.source.write_bytes(b"not raster data")
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.catalog.open(True) as db:
            db.execute("""INSERT INTO images(id,root,path,digest,width,height,orientation,problem,present,stamp)
                          VALUES(7,?,?,?,1,2,6,'',1,8)""", (rid, self.source.name, self.sha))
        labels = self.root / "labels.csv"
        labels.write_bytes(b"name,category\nbow,0\n")
        self.profile = dict(schema_version=1, name="Full", detectors=[],
                            tagger=dict(model="vit", weights_sha256="a"*64,
                                        labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest()),
                            full=dict(gen_threshold=.4, char_threshold=.7))
        local = dict(python=str(Path(sys.executable).absolute()), wd_models=str(self.root),
                     yolo_models=str(self.root), devices=dict(cpu=dict(
                         versions_sha256="b"*64, workspace=dict(ram=1, vram=0))))
        self.row = dict(id="full", profile=self.profile, vocabulary=str(labels), local=local, remote=None)
        self.settings = self.catalog.data / "tag-execution.json"
        self.save()
        self.job = dict(id="job", mode="local", device="cpu", items=[dict(id=7, stamp=8)], profile="full")
        self.wire = Wire(self.root / "fixture")
        self.server = self.enterContext(patch("manager.pod_local.LocalServer")).return_value
        self.server.transport = self.wire
        self.server.start.side_effect = self.wire.start
        self.enterContext(patch.dict(sys.modules, {"torch": None, "Scripts.optimizer_executor": None}))
        self.enterContext(patch("PIL.Image.open", side_effect=AssertionError))
        self.enterContext(patch.object(engine.LowRamMonitor, "preflight",
                                       return_value=dict(ok=True, available_bytes=4 << 30)))
        self.enterContext(patch.object(engine.time, "sleep"))
        self.progress = []

    def save(self):
        self.settings.write_text(json.dumps(dict(schema="tag-execution-v1", profiles=[self.row])))
        self.settings.chmod(0o600)

    def execute(self, cancelled=lambda: False):
        with self.catalog.open(True) as db:
            db.execute("INSERT INTO tag_jobs(id,request,state) VALUES(?,?,'running')",
                       (self.job["id"], json.dumps(self.job)))
            rows = [engine.index.frame(db, i["id"]) for i in self.job["items"]]
            db.execute("INSERT INTO tag_job_bindings VALUES(?,?)",
                       (self.job["id"], binding(("standalone", "c"*64), rows)))
        return engine.execute(self.catalog, self.job, self.progress.append, cancelled)

    def test_operator_only(self):
        self.assertEqual(engine.profiles(self.catalog), [dict(id="full", name="Full")])
        self.settings.write_text('{"schema":"bad","schema":"tag-execution-v1","profiles":[]}')
        self.assertEqual(engine.profiles(self.catalog), [])
        self.settings.unlink()
        self.assertEqual(engine.profiles(self.catalog), [])
        with self.assertRaises(TagRejected):
            self.execute()
        self.server.start.assert_not_called()

    def test_local_v2(self):
        self.assertEqual(self.execute(), [dict(id=7, caption="bow")])
        self.assertEqual(self.progress, [0, 1])
        self.assertEqual(self.wire.uploads, [self.source.read_bytes()])
        entry, = self.wire.spec.entries
        self.assertEqual((entry.width, entry.height), (2, 1))
        self.assertNotIn(self.source.name, str(self.server.start.call_args))
        self.server.close.assert_called_once()
        self.assertFalse(self.source.with_suffix(".txt").exists())
        with self.catalog.open() as db:
            self.assertEqual(tuple(db.execute("SELECT stamp,head FROM images").fetchone()), (8, None))
        self.assertEqual(len(list(self.catalog.data.rglob("receipt.json"))), 1)

    def test_no_upload_on_wrong_version(self):
        self.row["local"]["devices"]["cpu"]["versions_sha256"] = "f"*64
        self.save()
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.routes)
        self.server.close.assert_called_once()

    def test_closed_before_open(self):
        with self.catalog.open(True) as db:
            # The FK to the split is deferred; roll this fixture back before commit.
            db.execute("""INSERT INTO optimizer_split_frames
                VALUES('split','ref','id','group','closed',?,NULL,'{}')""", (self.sha,))
            with patch.object(engine.index, "digest", side_effect=AssertionError) as read:
                with self.assertRaises(AccessDenied):
                    engine._source(db, self.job["items"][0], "1"*32)
                read.assert_not_called()
            db.rollback()

    def test_protected_split_requires_verified_distinct_pixels(self):
        item = self.job["items"][0]
        for pixel in (None, "d"*64, "e"*64):
            with self.subTest(pixel=pixel), self.catalog.open(True) as db:
                db.execute("""INSERT INTO optimizer_split_frames
                    VALUES('split','ref','id','group','analysis',?,NULL,?)""",
                    ("c"*64, json.dumps(dict(pixel_sha256="d"*64))))
                if pixel:
                    db.execute("INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)",
                               (self.sha, pixel))
                if pixel == "e"*64:
                    check_inputs(db, [Item(**item)])
                    engine._source(db, item, "1"*32)
                else:
                    with self.assertRaises(AccessDenied):
                        check_inputs(db, [Item(**item)])
                    with patch.object(engine.index, "safe", side_effect=AssertionError):
                        with self.assertRaises(AccessDenied):
                            engine._source(db, item, "1"*32)
                db.rollback()

    def test_changed_input(self):
        self.job["items"][0]["stamp"] += 1
        with self.assertRaises(TagRejected):
            self.execute()
        self.job["id"] = "other"
        self.job["items"][0]["stamp"] = 8
        self.source.write_bytes(b"not raster datX")
        with self.assertRaises(TagRejected):
            self.execute()
        self.server.start.assert_not_called()

    def test_change_during_bootstrap_prevents_put(self):
        def start(config):
            info = self.wire.start(config)
            self.source.write_bytes(b"not raster datX")
            return info

        self.server.start.side_effect = start
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.routes)
        self.server.close.assert_called_once()

    def test_corrupt_caption_never_returned(self):
        self.wire.corrupt = True
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(list(self.catalog.data.rglob("receipt.json")))

    def test_confirmed_cancel(self):
        with self.assertRaises(CancelledError):
            self.execute(lambda: bool(self.progress))
        self.assertEqual(self.wire.routes[-1], ("POST", f"/v1/jobs/{self.wire.remote}/cancel"))

    def test_confirmed_failure_pauses_only_for_bound_memory_code(self):
        for code in ("memory", "low_ram"):
            with self.subTest(code=code):
                self.job["id"] = code
                self.wire.routes.clear()
                self.wire.diagnostic = dict(code=code)
                self.server.close.reset_mock()
                with self.assertRaises(TagPaused) as caught:
                    self.execute()
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(caught.exception.args, (code,))
                self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 1)
                self.assertEqual([r for r in self.wire.routes if r[1].endswith("/diagnostic")],
                                 [("GET", f"/v1/jobs/{self.wire.remote}/diagnostic")])
                self.assertFalse(any(path.endswith("/result") for _, path in self.wire.routes))
                self.server.close.assert_called_once()
                self.assert_recovered_pause(code)

    def assert_recovered_pause(self, code):
        work = self.unknown()
        routes = list(self.wire.routes)
        with self.assertRaises(TagPaused) as caught:
            engine.reconcile(self.catalog, self.job)
        self.assertEqual(caught.exception.args, (code,))
        self.assertEqual(self.wire.routes, routes)
        return work

    def test_public_reconcile_recovers_lost_pause_only_with_matching_evidence(self):
        self.wire.diagnostic = dict(code="memory")
        with self.assertRaises(TagPaused):
            self.execute()
        work = self.unknown()
        pending = work.parent / "pending"
        pending.write_text(work.name, encoding="ascii")
        routes = list(self.wire.routes)
        pause = work / "pause.json"
        original = engine._load(pause)
        pause.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        engine._save(pause, dict(original, code="low_ram"))
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        engine._save(pause, original)
        closed = work / "closed.json"
        exit_proof = closed.read_bytes()
        closed.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue(pending.exists())
        closed.write_bytes(exit_proof)
        with self.assertRaises(TagPaused) as caught:
            engine.reconcile(self.catalog, self.job)
        self.assertEqual(caught.exception.code, "memory")
        self.assertFalse(pending.exists())
        with closing(sqlite3.connect(work / "pod-jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET blocked=1")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertEqual(self.wire.routes, routes)

    def test_pause_checkpoint_failure_keeps_fence(self):
        save = engine._save

        def interrupt(path, data):
            if path.name == "dispatch.json" and "pause" in data:
                raise OSError("private-data")
            save(path, data)

        self.wire.diagnostic = dict(code="memory")
        with patch.object(engine, "_save", side_effect=interrupt), self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_crash_after_local_close_recovers_already_sealed_pause(self):
        work = self.catalog.data / "tag-execution" / digest(self.job["id"])
        self.wire.diagnostic = dict(code="memory")
        observed = []
        save = engine._save

        def closing_server():
            observed.append((engine._load(work / "pause.json"),
                             engine._load(work / "dispatch.json")["pause"]))

        def crash(path, data):
            save(path, data)
            if path.name == "closed.json":
                raise SystemExit

        self.server.close.side_effect = closing_server
        with patch.object(engine, "_save", side_effect=crash), self.assertRaises(SystemExit):
            self.execute()
        proof, seal = observed[0]
        self.assertEqual(seal, digest(proof))
        self.assertEqual(proof["stage"], "diagnostic")
        self.assertTrue((work.parent / "pending").exists())
        self.assert_recovered_pause("memory")
        self.assertFalse((work.parent / "pending").exists())

    def test_incomplete_pause_write_cannot_recover_as_failed(self):
        self.wire.diagnostic = dict(code="memory")
        save = engine._save

        def interrupt(path, data):
            if path.name == "pause.json":
                raise OSError
            save(path, data)

        with patch.object(engine, "_save", side_effect=interrupt), self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        self.assertTrue((work / "closed.json").exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def assert_pause_marker_creation_failure(self):
        touch = Path.touch
        attempted = []

        def fail_marker(path, *args, **kwargs):
            if path.name == "pause-incomplete":
                attempted.append(path)
                raise OSError("marker not created")
            return touch(path, *args, **kwargs)

        with patch.object(Path, "touch", fail_marker), self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        self.assertEqual(attempted, [work / "pause-incomplete"])
        for name in ("pause-incomplete", "pause.json", "failed.json"):
            self.assertFalse((work / name).exists())
        routes = list(self.wire.routes)
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())
        self.assertEqual(self.wire.routes, routes)
        return work

    def test_missing_first_pause_marker_after_diagnostic_is_not_failed(self):
        self.wire.diagnostic = dict(code="memory")
        work = self.assert_pause_marker_creation_failure()
        self.assertEqual(engine._load(work / "dispatch.json")["state"], "failed")
        self.assertTrue((work / "closed.json").exists())

    def test_missing_first_pause_marker_during_input_is_not_failed(self):
        refusal = LowRamRefusal(REASON_RESERVE, "private-data", {})
        with patch.object(engine.LowRamMonitor, "preflight", side_effect=[dict(ok=True), refusal]):
            work = self.assert_pause_marker_creation_failure()
        self.assertEqual(engine._load(work / "dispatch.json")["sent"], 0)
        self.assertTrue((work / "closed.json").exists())

    def test_missing_first_pause_marker_before_placement_is_not_failed(self):
        refusal = LowRamRefusal(REASON_RESERVE, "private-data", {})
        with patch.object(engine.LowRamMonitor, "preflight", side_effect=refusal):
            self.assert_pause_marker_creation_failure()
        self.server.start.assert_not_called()

    def test_failure_requires_matching_positive_witness(self):
        self.wire.diagnostic = dict(code="invalid")
        with self.assertRaises(TagRejected):
            self.execute()
        work = self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        engine._save(work / "failed.json", dict(dispatch="0" * 64))
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        (work / "failed.json").unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")

    def test_crash_after_remote_revocation_recovers_pause_without_another_get(self):
        self.remote()
        self.wire.diagnostic = dict(code="low_ram")
        revoke = engine._revoke

        def crash(client):
            revoke(client)
            raise SystemExit

        with patch.object(engine, "_revoke", side_effect=crash), self.assertRaises(SystemExit):
            self.execute()
        work = self.assert_recovered_pause("low_ram")
        self.assertFalse((work.parent / "pending").exists())
        self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)

    def test_bad_diagnostic_preserves_failure(self):
        for i, payload in enumerate((
                {}, dict(code="cuda_unavailable"), dict(code=["low_ram"]),
                dict(code="memory", job_id="f"*32), dict(code="memory", plan_sha256="b"*64),
                dict(code="memory", detail="private-data"))):
            with self.subTest(payload=payload):
                self.job["id"] = f"bad-{i}"
                self.wire.routes.clear()
                self.wire.diagnostic = payload
                with self.assertRaises(TagRejected) as caught:
                    self.execute()
                self.assertNotIn("private-data", str(caught.exception))
                self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)

    def test_diagnostic_failure_not_retried(self):
        def disconnected(method, path):
            if path.endswith("/diagnostic"):
                raise ConnectionError("private-data")

        self.wire.observe = disconnected
        self.wire.diagnostic = dict(code="memory")
        with self.assertRaises(TagRejected) as caught:
            self.execute()
        self.assertNotIn("private-data", str(caught.exception))
        self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)

    def test_expired_lease_skips_diagnostic(self):
        expired = False

        def observe(method, path):
            nonlocal expired
            if path == f"/v1/jobs/{self.wire.remote}":
                expired = True

        self.wire.observe = observe
        self.wire.diagnostic = dict(code="memory")
        with patch.object(engine._LocalLease, "active", lambda owner, s: not expired), \
                self.assertRaises(TagRejected):
            self.execute()
        self.assertTrue(expired)
        self.assertFalse(any(p.endswith("/diagnostic") for _, p in self.wire.routes))

    def test_diagnostic_cannot_override_shutdown_failure(self):
        self.wire.diagnostic = dict(code="low_ram")
        self.server.close.side_effect = TimeoutError
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)
        self.assertTrue((self.catalog.data / "tag-execution" / "pending").exists())
        work = self.unknown()
        self.assertTrue((work / "pause.json").exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")

    def test_diagnostic_cannot_override_journal_change(self):
        def change(method, path):
            if path.endswith("/diagnostic"):
                ledger, = self.catalog.data.rglob("pod-jobs.sqlite")
                with closing(sqlite3.connect(ledger)) as db, db:
                    db.execute("UPDATE jobs SET blocked=1")

        self.wire.observe = change
        self.wire.diagnostic = dict(code="memory")
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)

    def test_preflight_distinguishes_low_ram_from_missing_telemetry(self):
        for reason, expected in ((REASON_RESERVE, TagPaused), (REASON_TELEMETRY, TagRejected)):
            self.job["id"] = reason
            refusal = LowRamRefusal(reason, "private-data", {})
            with patch.object(engine.LowRamMonitor, "preflight", side_effect=refusal), \
                    self.assertRaises(expected) as caught:
                self.execute()
            self.assertNotIn("private-data", str(caught.exception))
            if expected is TagPaused:
                self.assertEqual(caught.exception.code, "low_ram")
                self.assert_recovered_pause("low_ram")
        self.server.start.assert_not_called()
        self.assertFalse(self.wire.routes)

    def test_confirmed_bootstrap_refusal_pauses_before_provision(self):
        from manager.pod_local import LocalResourceRefused

        self.server.tree_empty = True
        self.server.returncode = 2
        with patch.object(engine, "provision", side_effect=AssertionError) as provision:
            for code in ("low_ram", "memory", "cuda_unavailable"):
                with self.subTest(code=code):
                    self.job["id"] = code
                    if code == "cuda_unavailable":
                        self.job["device"] = "cuda"
                        self.row["local"]["devices"]["cuda"] = dict(
                            versions_sha256="b"*64, workspace=dict(ram=1, vram=1))
                        self.save()
                    self.server.start.side_effect = LocalResourceRefused(code)
                    with self.assertRaises(TagPaused) as caught:
                        self.execute()
                    self.assertEqual(caught.exception.args, (code,))
                    self.assert_recovered_pause(code)
            provision.assert_not_called()
        self.server.close.assert_not_called()
        self.assertFalse(self.wire.routes)

    def test_unconfirmed_bootstrap_exit_overrides_resource_refusal(self):
        from manager.pod_local import LocalResourceRefused

        self.server.tree_empty = False
        self.server.start.side_effect = LocalResourceRefused("memory")
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertTrue((self.catalog.data / "tag-execution" / "pending").exists())
        self.assertFalse(self.wire.routes)

    def test_resource_exception_after_handoff_is_not_a_bootstrap_pause(self):
        from manager.pod_local import LocalResourceRefused

        def disconnected(method, path):
            if (method, path) == ("POST", "/v1/jobs"):
                raise LocalResourceRefused("memory")

        self.wire.observe = disconnected
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 1)
        self.assertFalse(any(p.endswith("/diagnostic") for _, p in self.wire.routes))

    def test_upload_lease_reserve_refusal_survives_sanitized_denied(self):
        refusal = LowRamRefusal(REASON_RESERVE, "private-data", {})
        with patch.object(engine.LowRamMonitor, "preflight",
                          side_effect=[dict(ok=True), refusal]) as probe, self.assertRaises(TagPaused) as caught:
            self.execute()
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(caught.exception.args, ("low_ram",))
        work = self.assert_recovered_pause("low_ram")
        self.assertNotIn("private-data", (work / "pause.json").read_text())
        self.assertFalse(self.wire.routes)
        with closing(sqlite3.connect(work / "pod-jobs.sqlite")) as db, db:
            self.assertEqual(db.execute("SELECT sent FROM jobs").fetchone(), (0,))
            db.execute("UPDATE jobs SET sent=1")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")

    def test_low_ram_during_put_does_not_repeat_input_or_submit(self):
        def observe(method, path):
            if method == "PUT":
                engine.LowRamMonitor.preflight.side_effect = LowRamRefusal(REASON_RESERVE, "private-data", {})

        self.wire.observe = observe
        with self.assertRaises(TagPaused):
            self.execute()
        self.assert_recovered_pause("low_ram")
        self.assertEqual([m for m, _ in self.wire.routes if m != "GET"], ["PUT"])
        self.assertFalse(self.wire.uploads)

    def test_upload_telemetry_failure_does_not_pause_or_reprobe(self):
        refusal = LowRamRefusal(REASON_TELEMETRY, "private-data", {})
        with patch.object(engine.LowRamMonitor, "preflight",
                          side_effect=[dict(ok=True), refusal]) as probe, self.assertRaises(TagRejected) as caught:
            self.execute()
        self.assertEqual(probe.call_count, 2)
        self.assertNotIn("private-data", str(caught.exception))
        self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertFalse(self.wire.routes)

    def test_unrelated_transport_refusal_does_not_explain_denied(self):
        def observe(method, path):
            if method == "PUT":
                raise LowRamRefusal(REASON_RESERVE, "private-data", {})

        self.wire.observe = observe
        with self.assertRaises(TagRejected) as caught:
            self.execute()
        self.assertNotIn("private-data", str(caught.exception))
        self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertEqual([m for m, _ in self.wire.routes if m != "GET"], ["PUT"])

    def test_loopback_owner_preflight_during_input_health(self):
        from manager.pod_loopback import LoopbackTransport

        for reason, expected in ((REASON_RESERVE, TagPaused), (REASON_TELEMETRY, TagRejected)):
            self.job["id"] = reason

            def verify(*args, deadline):
                raise LowRamRefusal(reason, "private-data", {})

            self.server.transport = LoopbackTransport(port=1234, node=self.wire.node,
                                                      token="fixture", verify=verify)
            with patch("manager.pod_loopback.http.client.HTTPConnection") as connection, \
                    self.assertRaises(expected) as caught:
                self.execute()
            connection.return_value.connect.assert_not_called()
            self.assertNotIn("private-data", str(caught.exception))
            if expected is TagPaused:
                self.assert_recovered_pause("low_ram")
            else:
                self.unknown()
                self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")

    def test_guard_lease_only_reports_reserve_for_tag_input(self):
        client = engine.configured_client(self.remote())
        lease, session = client.lease, client.session
        checked = engine._InputGuard(lease)
        with patch.object(engine.LowRamMonitor, "preflight", return_value=dict(ok=True)) as probe:
            self.assertTrue(checked.active(session))
            probe.assert_called_once_with()
            probe.side_effect = LowRamRefusal(REASON_RESERVE, "private-data", {})
            self.assertFalse(lease.active(session))
            with self.assertRaises(engine._InputReserve):
                checked.active(session)
            self.assertEqual(probe.call_count, 3)
            probe.side_effect = LowRamRefusal(REASON_TELEMETRY, "private-data", {})
            self.assertFalse(lease.active(session))
            self.assertFalse(checked.active(session))
            self.assertEqual(probe.call_count, 5)
            lease.revoke(session)
            probe.side_effect = LowRamRefusal(REASON_RESERVE, "private-data", {})
            self.assertFalse(checked.active(session))
            self.assertEqual(probe.call_count, 5)
        self.assertFalse(self.wire.routes)

    def test_remote_reserve_during_streaming_precedes_revocation(self):
        directory = self.remote()

        def observe(method, path):
            if method == "PUT":
                engine.LowRamMonitor.preflight.side_effect = LowRamRefusal(REASON_RESERVE, "private-data", {})

        self.wire.observe = observe
        with self.assertRaises(TagPaused):
            self.execute()
        work = self.assert_recovered_pause("low_ram")
        self.assertEqual([m for m, _ in self.wire.routes if m != "GET"], ["PUT"])
        self.assertFalse(self.wire.uploads)
        revoked, = directory.glob("pod-lease.json.revoked-*")
        revoked.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work / "pause.json").exists())

    def test_remote_telemetry_failure_during_streaming_is_not_low_ram(self):
        self.remote()

        def observe(method, path):
            if method == "PUT":
                engine.LowRamMonitor.preflight.side_effect = LowRamRefusal(REASON_TELEMETRY, "private-data", {})

        self.wire.observe = observe
        with self.assertRaises(TagRejected):
            self.execute()
        work = self.unknown()
        self.assertFalse((work / "pause.json").exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertEqual([m for m, _ in self.wire.routes if m != "GET"], ["PUT"])

    def test_remote_revocation_is_not_a_resource_refusal(self):
        directory = self.remote()

        def observe(method, path):
            if method == "PUT":
                (directory / "pod-lease.json").write_text('{"active":false}')
                engine.LowRamMonitor.preflight.side_effect = LowRamRefusal(REASON_RESERVE, "private-data", {})

        self.wire.observe = observe
        with self.assertRaises(TagRejected):
            self.execute()
        work = self.unknown()
        self.assertFalse((work / "pause.json").exists())
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)

    def unknown(self):
        with self.catalog.open(True) as db:
            db.execute("UPDATE tag_jobs SET state='unknown' WHERE id=?", (self.job["id"],))
        return self.catalog.data / "tag-execution" / digest(self.job["id"])

    def test_unsent_is_failed_not_unknown(self):
        self.wire.missing = True
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)
        work = self.unknown()
        self.assertFalse((work.parent / "pending").exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")

    def test_lost_ack_conflict_is_not_permission_to_repeat_post(self):
        self.wire.lose_ack = True
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 1)
        self.assertEqual(len(self.wire.uploads), 1)
        work = self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_submit_conflict_is_not_a_receipt(self):
        def conflict(method, path):
            if (method, path) == ("POST", "/v1/jobs"):
                raise Conflict

        self.wire.observe = conflict
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 1)

    def test_write_lock_only_during_put_and_dispatch(self):
        probes = []

        def observe(method, path):
            with closing(sqlite3.connect(self.catalog.file, timeout=0)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    self.assertEqual(exc.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                    probes.append((method, path, True))
                else:
                    probes.append((method, path, False))

        self.wire.observe = observe
        self.execute()
        self.assertEqual([m for m, _, busy in probes if busy], ["PUT", "POST"])
        self.assertTrue(any(path.endswith("/archive") and not busy for _, path, busy in probes))

    def test_revoke_after_upload_before_dispatch(self):
        def observe(method, path):
            if path == "/v1/inputs/health":
                with self.catalog.open(True) as db:
                    db.execute("UPDATE images SET stamp=stamp+1")

        self.wire.observe = observe
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertEqual(len(self.wire.uploads), 1)
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)
        work = self.unknown()
        self.assertFalse((work.parent / "pending").exists())
        with closing(sqlite3.connect(work / "pod-jobs.sqlite")) as db:
            self.assertEqual(db.execute("SELECT sent,remote,blocked FROM jobs").fetchall(), [(1, None, 0)])
        dispatch = work / "dispatch.json"
        proof = engine._load(dispatch)
        self.assertEqual(proof["phase"], "prewrite_denied")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        engine._save(dispatch, dict(proof, sha="0"*64))
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")

    def test_denial_after_arming_but_before_handoff(self):
        save = engine._save

        def revoke(path, data):
            save(path, data)
            if path.name == "sending.json":
                self.operator.write_text("d"*64, encoding="ascii")

        with patch.object(engine, "_save", side_effect=revoke), self.assertRaises(TagRejected):
            self.execute()
        work = self.unknown()
        self.assertTrue(engine._load(work / "dispatch.json")["armed"])
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)

    def test_missing_sending_marker_does_not_prove_prewrite_denial(self):
        def reject(method, path):
            if (method, path) == ("POST", "/v1/jobs"):
                raise ValueError("transport already entered")

        self.wire.observe = reject
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        (work / "sending.json").unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_operator_changed_while_sending_blocks_input(self):
        def observe(method, path):
            if method == "PUT":
                self.operator.write_text("d"*64, encoding="ascii")

        self.wire.observe = observe
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.uploads)
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)

    def test_submitting_before_client_commit_reconciles_unsent(self):
        with patch.object(engine, "_run", side_effect=engine.OutcomeUnknown), \
                patch.object(engine, "_checkpoint", side_effect=[None, OSError]):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute()
        work = self.unknown()
        self.assertEqual(engine._load(work / "dispatch.json")["phase"], "submitting")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertNotIn(("POST", "/v1/jobs"), self.wire.routes)

    def test_submitting_after_client_commit_requires_terminal_evidence(self):
        self.wire.offline = True
        with patch.object(engine, "_checkpoint", side_effect=[None, OSError]):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute()
        work = self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        with closing(sqlite3.connect(work / "pod-jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET sent=0")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_submitting_after_confirmed_cancel(self):
        with patch.object(engine, "_checkpoint", side_effect=[None, OSError]):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute(lambda: bool(self.progress))
        self.unknown()
        routes = list(self.wire.routes)
        self.assertEqual(engine.reconcile(self.catalog, self.job), "cancelled")
        self.assertEqual(self.wire.routes, routes)

    def test_before_attempt_requires_positive_proof(self):
        with patch.object(engine, "_inputs", side_effect=engine.OutcomeUnknown):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute()
        work = self.unknown()
        proof = work / "preparing.json"
        raw = proof.read_bytes()
        proof.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())
        proof.write_bytes(raw)
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertFalse((work.parent / "pending").exists())

    def test_missing_attempt_after_dispatch_cannot_be_treated_as_early_failure(self):
        self.wire.offline = True
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        (work / "attempt.json").unlink()
        (work / "bound.json").rename(work / "preparing.json")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_before_bind_needs_local_exit_proof(self):
        with patch.object(engine, "_bind", side_effect=engine.OutcomeUnknown):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute()
        work = self.unknown()
        closed = work / "closed.json"
        proof = closed.read_bytes()
        closed.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        closed.write_bytes(proof)
        self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
        self.assertFalse(self.wire.routes)

    def test_remote_before_bind_cannot_inspect_unpinned_ledger(self):
        directory = self.remote()
        with patch.object(engine, "_bind", side_effect=engine.OutcomeUnknown):
            with self.assertRaises(engine.OutcomeUnknown):
                self.execute()
        self.unknown()
        with patch.object(engine, "_snapshot", side_effect=AssertionError) as snapshot:
            self.assertEqual(engine.reconcile(self.catalog, self.job), "failed")
            snapshot.assert_not_called()
        self.assertTrue(list(directory.glob("pod-lease.json.revoked-*")))
        self.assertFalse(self.wire.routes)

    def test_offline_reconcile_published_result(self):
        result = self.execute()
        work = self.unknown()
        marker = work.parent / "pending"
        marker.write_text(work.name)
        routes = list(self.wire.routes)
        self.assertEqual(engine.reconcile(self.catalog, dict(self.job, device="cuda")), "unknown")
        self.assertTrue(marker.exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), result)
        self.assertFalse(marker.exists())
        marker.write_text(work.name)
        receipt, = work.rglob("receipt.json")
        receipt.write_text("{}")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue(marker.exists())
        self.assertEqual(self.wire.routes, routes)
        self.server.start.assert_called_once()

    def test_abnormal_server_exit_requires_reconciliation_even_with_receipt(self):
        from manager.pod_local import LocalServerExit

        self.server.close.side_effect = LocalServerExit(-9)
        with self.assertRaises(engine.OutcomeUnknown) as caught:
            self.execute()
        self.assertEqual(caught.exception.__cause__.returncode, -9)
        work = self.unknown()
        self.assertTrue((work / "closed.json").exists())
        self.assertTrue((work.parent / "pending").exists())
        routes = list(self.wire.routes)
        self.assertEqual(engine.reconcile(self.catalog, self.job), [dict(id=7, caption="bow")])
        self.assertEqual(self.wire.routes, routes)
        self.assertFalse((work.parent / "pending").exists())

    def test_unconfirmed_exit_cannot_create_closure_proof(self):
        self.server.close.side_effect = TimeoutError
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        self.assertFalse((work / "closed.json").exists())
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")

    def test_failed_start_does_not_repeat_cleanup(self):
        self.server.start.side_effect = TimeoutError("startup")
        self.server.tree_empty = False
        with self.assertRaises(engine.OutcomeUnknown) as caught:
            self.execute()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.server.close.assert_not_called()

    def test_reconcile_requires_exit_and_original_ledger(self):
        with self.assertRaises(CancelledError):
            self.execute(lambda: bool(self.progress))
        work = self.unknown()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "cancelled")
        closed = work / "closed.json"
        proof = closed.read_bytes()
        closed.unlink()
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        closed.write_bytes(proof)
        ledger = work / "pod-jobs.sqlite"
        ledger.rename(work / "saved")
        ledger.write_bytes((work / "saved").read_bytes())
        connect = sqlite3.connect

        def guarded(path, *args, **kwargs):
            if "pod-jobs.sqlite" in str(path):
                self.fail("attempted to open a substituted ledger")
            return connect(path, *args, **kwargs)

        with patch.object(sqlite3, "connect", side_effect=guarded) as calls:
            self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
            self.assertTrue(all("pod-jobs.sqlite" not in str(c) for c in calls.call_args_list))

    def test_sent_rollback_does_not_clear_fence(self):
        self.wire.offline = True
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        work = self.unknown()
        with closing(sqlite3.connect(work / "pod-jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET sent=0")
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertTrue((work.parent / "pending").exists())

    def test_ambiguous_submit_blocks_next_placement(self):
        self.wire.offline = True
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.unknown()
        routes = list(self.wire.routes)
        self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
        self.assertEqual(self.wire.routes, routes)
        self.job.update(mode="remote", device="cuda", id="next")
        with self.assertRaises(engine.OutcomeUnknown):
            self.execute()
        self.assertEqual(self.wire.routes.count(("POST", "/v1/jobs")), 1)

    def remote(self):
        self.job.update(mode="remote", device="cuda")
        directory = self.root / "operator"
        directory.mkdir()
        entry = Original("1"*32, self.sha, self.source.stat().st_size, "png", 2, 1)
        self.wire.start(dict(session_id="2"*32, generation=2, device="cuda",
                             entries=[asdict(entry)], profile=validate_profile(self.profile)))
        plan = self.wire.spec.plan
        ssh = dict(host="test.invalid", user="fixture", ssh_port=22, api_port=8189)
        (directory / "pod-known-hosts").write_text("test.invalid ssh-ed25519 AAAA")
        (directory / "pod-token").write_text("fixture")
        node = SSHTransport(**ssh, identity=directory / "pod-key",
                            known_hosts=directory / "pod-known-hosts", token="fixture").node
        session = pod_client.Session(PROTOCOL, node, plan.session_id, plan.generation, self.wire.journal,
                                     "tag", 2, 1, int(time.time()) + 300)
        ref, = pod_client.provision(directory / "pod-jobs.sqlite", session, [pod_client.Plan(plan.sha256, 1)])
        (directory / "pod-v1.json").write_text(json.dumps(dict(session=asdict(session), ssh=ssh,
            tag_spec=dict(plan=asdict(plan), entries=[asdict(entry)]))))
        (directory / "pod-lease.json").write_text(json.dumps(dict(session=asdict(session),
            active=True, until=int(time.time()) + 45)))
        self.row["remote"] = dict(directory=str(directory), ref=ref, session_sha256=digest(asdict(session)),
                                  plan_sha256=plan.sha256, own_host=True, isolated=True,
                                  cuda_verified=True, versions_verified=True)
        self.save()
        self.enterContext(patch.object(SSHTransport, "response", self.wire.response))
        return directory

    def test_remote_memory_diagnostic_precedes_revocation(self):
        directory = self.remote()
        self.wire.diagnostic = dict(code="memory")
        with self.assertRaises(TagPaused) as caught:
            self.execute()
        self.assertEqual(caught.exception.code, "memory")
        self.assertEqual(self.wire.routes[-1], ("GET", f"/v1/jobs/{self.wire.remote}/diagnostic"))
        self.assertEqual(sum(p.endswith("/diagnostic") for _, p in self.wire.routes), 1)
        self.assertTrue(list(directory.glob("pod-lease.json.revoked-*")))
        self.server.start.assert_not_called()
        self.assert_recovered_pause("memory")

    def test_remote_same_chain_one_shot(self):
        directory = self.remote()
        self.assertEqual(self.execute(), [dict(id=7, caption="bow")])
        self.assertTrue(list(directory.glob("pod-lease.json.revoked-*")))
        self.job["id"] = "next"
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertEqual(len(self.wire.uploads), 1)
        self.server.start.assert_not_called()

    def test_remote_reconcile_checks_claim_without_ssh(self):
        directory = self.remote()
        expected = self.execute()
        self.unknown()
        with patch.object(engine, "configured_client", side_effect=AssertionError) as connect:
            self.assertEqual(engine.reconcile(self.catalog, self.job), expected)
            (directory / "tag-execution.claim").write_text("0"*64)
            self.assertEqual(engine.reconcile(self.catalog, self.job), "unknown")
            connect.assert_not_called()

    def test_remote_no_fallback(self):
        self.job.update(mode="remote", device="cuda")
        with self.assertRaises(TagRejected):
            self.execute()
        self.remote()
        self.job["id"] = "other"
        self.row["remote"]["plan_sha256"] = "f"*64
        self.save()
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.routes)
        self.server.start.assert_not_called()

    def test_remote_authorization_bound_to_exact_file(self):
        self.remote()
        self.source.write_bytes(b"not raster datX")
        with self.catalog.open(True) as db:
            db.execute("UPDATE images SET digest=?", (hashlib.sha256(self.source.read_bytes()).hexdigest(),))
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.routes)

    def test_missing_operator_confirmation(self):
        self.remote()
        self.row["remote"]["isolated"] = False
        self.save()
        self.assertEqual(engine.profiles(self.catalog), [])
        with self.assertRaises(TagRejected):
            self.execute()
        self.assertFalse(self.wire.routes)
