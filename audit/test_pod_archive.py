"""In-process ASGI, synthetic JSONL, disposable journals. No raster or model imports."""
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import errno
import hashlib
import http.client
import io
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import zlib
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor
from audit.test_pod_client_pipeline import HOST, TOKEN
from manager import pod_client, pod_archive
from manager.pod_archive_wire import first_caption
from manager.pod_transport import SSHTransport
from wdv3_server import contract, inference, journal, manifest
from wdv3_server.archive_stream import V1, V2


def counters(count):
    return dict(wd_load=int(count > 0), wd_inference=count, yolo_load=0, yolo_inference=0, sam_inference=0)


def full_row(spec, index, profile=0):
    from Scripts.artifact_store import computation_key
    from Scripts.optimizer_parity import frame_signature
    from manager.optimizer_contract import digest
    from manager.optimizer_planner import policy_options
    from manager.pod_archive_check import _evidence_hash

    e = spec.entries[index]
    rgb = digest(index)
    pixels = computation_key("pixels", dict(size=[2, 1], mode="RGB", pixels=rgb, decode="exif-rgb-white-alpha-v1"))
    identity = dict(ref=e.ref, width=2, height=1, image_sha256=e.image_sha256,
                    pixel_sha256=digest(["rgba", index]), format="PNG", size=e.size, status="verified")
    wd = dict(files={"selected_tags.csv": spec.plan.vocabulary_sha256, "weights": "a"*64})
    wd["weights_sha256"] = digest({"weights": "a"*64})
    model = dict(identity=wd, labels_count=1, categories=dict(general=["bow"], character=[], ratings=[]))
    model["labels_sha256"] = _evidence_hash(model["categories"])
    values = dict(general=dict(bow=.8), character={}, ratings={})
    inputs = dict(pixels=pixels)
    key = computation_key("wd_full", dict(inputs=inputs, dependencies=[], model=wd))
    pub = dict(run_id="1"*32, generation=1, publication_id="2"*32)
    artifact = digest(dict(schema_version=1, computation_key=key, stage="wd_full", **pub,
                           dependencies=[], blobs={}, payload=values))
    stage = dict(stage="wd_full", computation_key=key, status="reused" if profile else "computed",
                 artifact_id=artifact, inputs=inputs, publication=pub)
    frame = dict(image_size=[2, 1], image_id=_evidence_hash([rgb, [2, 1]]), pixel_identity=pixels, geometry=dict(yolo=[], sam=[]),
                 detectors={}, source_settings=[], full_image=values)
    local = dict(score=.8, status="accepted", reason="threshold_pass")
    detail = dict(values, raw_scores=values, decisions=dict(general=dict(bow=local), character={}))
    result = dict(frame, full_image=detail, model=model, stage="results", merged_tags=dict(values, caption="bow"),
                  decisions=[dict(local, reason="merged", tag="bow", category="general", source="full", region_id=None)],
                  settings=dict(sources=[], options=policy_options(spec.profiles[profile])))
    return dict(identity=identity, rgb_sha256=rgb, index=index, profile=profile, stages=[stage], caption="bow",
                raw=dict(frames=[frame], model=model), result=result, parity=frame_signature(result))


class _Fixture(unittest.TestCase):
    schema = V1

    def setUp(self):
        LowRamMonitor().preflight()
        from fastapi.testclient import TestClient

        self.enterContext(patch.dict(sys.modules, {"PIL.Image": None, "torch": None,
                                                  "Scripts.optimizer_executor": None}))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.output = root / "operator"
        self.labels = root / "labels.csv"
        self.labels.write_bytes(b"name,category\nbow,0\n")
        entries = tuple(manifest.Original(f"{i:032x}", contract.digest(i), 4, "png", 2, 1, f"{i:032x}")
                        for i in range(17))
        profiles = (dict(schema_version=1, name="fixture", tagger=dict(model="vit", weights_sha256="a"*64), detectors=[],
                         full=dict(gen_threshold=.4, char_threshold=.7)),)
        p = contract.Plan(contract.PROTOCOL, "a"*32, 1, "tag", "ordinary", None,
                          tuple(e.commitment for e in entries), manifest.schedule(entries),
                          contract.digest(profiles), manifest.LIMITS, "1"*64,
                          hashlib.sha256(self.labels.read_bytes()).hexdigest())
        self.spec = inference.Inference(p, entries, profiles)
        grants = dict(protocol=p.protocol, session_id=p.session_id, generation=1, role=p.role, plans=[p.sha256])
        self.queue = root / "queue"
        jid = journal.initialize(self.queue, (p,), grants)
        self.release = threading.Event()
        self.second = threading.Event()
        self.starts = 0
        self.enterContext(patch.object(inference, "_series", self.series))
        app = inference.create_tag_app(spec=self.spec, settings={}, workspace=manifest.Memory(1, 1),
            directory=root / "pod", available=lambda: manifest.Memory(2 << 30, 0), path=self.queue,
            token=TOKEN, journal_id=jid, grants=grants, schema=self.schema,
            cdn_pins={e.ref: e.commitment for e in entries})
        self.api = self.enterContext(TestClient(app, base_url="http://127.0.0.1"))
        # Feed the actual ASGI replies into the HTTP parser without sockets or SSH.
        @contextmanager
        def response(ssh, method, route, headers, blocks, size, seconds):
            fields = dict(line.split(": ", 1) for line in headers.splitlines() if line)
            reply = self.api.request(method, route, headers=dict(fields, Authorization="Bearer " + TOKEN),
                                     content=b"".join(blocks))
            head = (f"HTTP/1.1 {reply.status_code} Reply\r\nContent-Length: {len(reply.content)}\r\n"
                    f"Content-Type: {reply.headers.get('content-type', '')}\r\n\r\n")
            from types import SimpleNamespace
            sock = SimpleNamespace(makefile=lambda *_: io.BytesIO(head.encode() + reply.content))
            with http.client.HTTPResponse(sock) as parsed:
                parsed.begin()
                yield parsed
        self.enterContext(patch.object(SSHTransport, "response", response))
        self.addCleanup(self.release.set)
        pin = root / "hosts"
        pin.write_text(f"{HOST} ssh-ed25519 AAAA")
        transport = SSHTransport(HOST, "fixture", 22, 8189, root / "key", pin, TOKEN)
        session = pod_client.Session(p.protocol, transport.node, p.session_id, 1, jid, p.role,
                                     20, 10, int(time.time()) + 300)
        self.path = root / "ledger"
        self.ref, = pod_client.provision(self.path, session, [pod_client.Plan(p.sha256, 10)])
        self.active_guard = True
        self.client = pod_client.PodClient(self.path, session, self, transport, tag_spec=(p, entries))
        self.final = self.output / p.sha256
        self.partial = self.output / ("." + p.sha256 + ".partial")
        self.call("submit")
        self.assertTrue(self.second.wait(5))

    def active(self, session):
        return self.active_guard and LowRamMonitor().preflight()["ok"]

    def series(self, spec, settings, workspace, available, upload, pins, directory,
               out, progress, cancelled, event, hooks, resident=None):
        self.assertIsNone(resident)
        self.starts += 1
        def emit(kind, record):
            if self.schema == V1:
                inference._write(out, record)
            elif kind == "frame":
                out.row(record)
            else:
                out.section(kind, record)
        emit("header", dict(schema=self.schema, **asdict(spec)))
        for i, entry in enumerate(spec.entries):
            if i == 1:
                self.second.set()
                if not self.release.wait(15):
                    raise TimeoutError
            event(dict(event="caption", caption="bow", ref=entry.ref))
            if self.schema == V1:
                out.write(" " * 65536)  # exercise a durable MiB boundary with tiny JSON objects
            emit("frame", full_row(spec, i))
            progress(i+1)
        emit("end", dict(end=spec.plan.sha256, counters=[counters(len(spec.entries))]))

    def call(self, action):
        return self.client.call(self.ref, action)

    def finish(self):
        self.release.set()
        for _ in range(20):
            if self.call("status")["state"] == "completed":
                break
        self.assertIn("result", self.call("result"))

    def transfer(self):
        return pod_archive.import_archive(self.client, self.ref, self.spec, root=self.output,
            vocabulary=self.labels, maximum=2 << 20, traffic_limit=2 << 20, schema=self.schema)


class _Attacks:
    def _attack(self, substitute):
        self.finish()
        confirm = pod_archive.confirm
        def change(*args):
            confirm(*args)
            data = self.partial / "archive.jsonl"
            if substitute:
                # Byte-identical replacement (including preserved mtime).
                copy = data.with_suffix(".copy")
                shutil.copy2(data, copy)
                copy.replace(data)
            else:
                with data.open("r+b") as output:
                    output.write(b"!")
        with patch.object(pod_archive, "confirm", side_effect=change) as probe, self.assertRaises(pod_client.Denied):
            self.transfer()
        probe.assert_called_once()
        self.assertFalse(self.final.exists())
        self.assertFalse((self.partial / "receipt.json").exists())
        with self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertEqual(self.starts, 1)

    def test_confirm_replacement(self):
        self._attack(True)

    def test_confirm_in_place(self):
        self._attack(False)

    def test_move_is_not_a_commit(self):
        self.finish()
        rename = Path.rename
        def swap(path, target):
            result = rename(path, target)
            if path == self.partial:
                self.assertFalse((target / "receipt.json").exists())
                with (target / "archive.jsonl").open("r+b") as stream:
                    stream.write(b"!")
            return result
        with patch.object(Path, "rename", swap), self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.starts, 1)

    def test_ranges_hash_validated_bytes(self):
        self.finish()
        result = self.transfer()
        with (self.final / "archive.jsonl").open("rb") as stream:
            for r in result["ranges"]:
                stream.seek(r["offset"])
                self.assertEqual(hashlib.sha256(stream.read(r["stop"]-r["offset"])).hexdigest(), r["sha256"])
        self.assertEqual(self.transfer(), result)

    def test_validation_must_consume_pinned_bytes(self):
        self.finish()
        # Equivalent JSON and a different byte stream. Rehashing the file
        # separately would miss the discrepancy in the validator's input.
        original = pod_archive._ValidatedBytes.readline
        def altered(reader, size):
            if reader.stream.tell() == 0:
                data = reader.stream.readline(size)
                self.assertLess(len(data), size)
                return reader._record(b" " + data)
            return original(reader, size)
        with patch.object(pod_archive._ValidatedBytes, "readline", altered), self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.starts, 1)


class ArchiveV2(_Attacks, _Fixture):
    schema = V2

    def _after_move(self, committed=False):
        self.finish()
        with patch.object(Path, "rename", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.transfer()
        # Reproduce the on-disk crash state, bypassing normal exception cleanup.
        self.partial.rename(self.final)
        if committed:
            (self.final / "receipt.pending").rename(self.final / "receipt.json")
        else:
            self.assertTrue((self.final / "receipt.pending").is_file())

    def _recover(self):
        with patch.object(pod_archive, "receive", side_effect=AssertionError("second download")):
            receipt = self.transfer()
            self.assertEqual(self.transfer(), receipt)
        self.assertEqual(receipt["status"], "imported")
        self.assertEqual(self.starts, 1)
        self.assertEqual(json.loads((self.final / "receipt.json").read_bytes()), receipt)
        self.assertEqual(json.loads((self.final / "progress.json").read_bytes())["receipt"],
                         contract.digest(receipt))

    def test_crash_after_directory_move(self):
        self._after_move()
        with patch.object(self.client, "ready", return_value=False), self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse((self.final / "receipt.json").exists())
        self._recover()

    def test_crash_after_marker_move_and_corrupt_marker(self):
        self._after_move(committed=True)
        self._recover()
        marker = self.final / "receipt.json"
        body = json.loads(marker.read_bytes())
        body["ranges"][0]["sha256"] = "0"*64
        marker.write_bytes(pod_client.canonical(body))
        with self.assertRaises(pod_client.Denied):
            self.transfer()

    def test_lost_pinned_receipt_or_progress(self):
        self._after_move()
        with patch.object(pod_archive, "receive", side_effect=AssertionError("second download")):
            # Missing pending marker is rejected before publication starts.
            with self.subTest(missing="receipt.pending"):
                pending = self.final / "receipt.pending"
                saved = pending.read_bytes()
                progress = (self.final / "progress.json").read_bytes()
                pending.unlink()
                with self.assertRaises(pod_client.Denied):
                    self.transfer()
                self.assertFalse(self.partial.exists())
                self.assertFalse((self.final / "receipt.json").exists())
                self.assertEqual((self.final / "progress.json").read_bytes(), progress)
                pending.write_bytes(saved)
            # Missing progress fails inside publication, rolling the directory back.
            with self.subTest(missing="progress.json"):
                (self.final / "progress.json").unlink()
                with self.assertRaises(pod_client.Denied):
                    self.transfer()
                self.assertFalse(self.final.exists())
                self.assertFalse((self.partial / "receipt.json").exists())
                self.assertEqual((self.partial / "receipt.pending").read_bytes(), saved)
                self.assertFalse((self.partial / "progress.json").exists())
                with self.assertRaises(pod_client.Denied):
                    self.transfer()
                (self.partial / "progress.json").write_bytes(progress)
        self._recover()

    def test_full_during_download_progress_pending_and_receipt_progress(self):
        self.finish()
        save = pod_archive._save
        def fail(path, value):
            if path.name == target:
                raise OSError(errno.ENOSPC, "fixture full")
            save(path, value)
        target = "progress.json"
        with patch.object(pod_archive, "_save", fail), self.assertRaises(OSError) as exc:
            self.transfer()
        self.assertEqual(exc.exception.errno, errno.ENOSPC)
        with patch.object(pod_archive, "receive", side_effect=AssertionError("second download")):
            for target in ("receipt.pending", "progress.json"):
                with patch.object(pod_archive, "_save", fail), self.assertRaises(OSError) as exc:
                    self.transfer()
                self.assertEqual(exc.exception.errno, errno.ENOSPC)
                self.assertFalse(self.final.exists())
        self.assertTrue((self.partial / "receipt.pending").is_file())
        self._recover()

    def test_directory_sync_full_before_and_after_marker(self):
        self._after_move()
        sync = pod_archive._sync
        def fail(directory):
            if directory == target:
                raise OSError(errno.ENOSPC, "fixture sync")
            sync(directory)
        for target in (self.output, self.final):
            with patch.object(pod_archive, "_sync", fail), self.assertRaises(OSError) as exc:
                self.transfer()
            self.assertEqual(exc.exception.errno, errno.ENOSPC)
            self.assertFalse(self.final.exists())
            self.assertTrue((self.partial / "receipt.pending").is_file())
        self._recover()

    def test_reverse_renames_sync_even_when_cleanup_sync_fails(self):
        self._after_move()
        calls = []
        original = OSError(errno.ENOSPC, "publication")

        def fail(directory):
            calls.append(directory)
            if len(calls) == 2:
                self.assertTrue((directory / "receipt.json").exists())
                raise original
            if len(calls) == 3:
                self.assertTrue((directory / "receipt.pending").exists())
            if len(calls) >= 3:
                raise OSError(errno.EIO, "rollback")

        with patch.object(pod_archive, "_sync", fail), self.assertRaises(OSError) as exc:
            self.transfer()
        self.assertIs(exc.exception, original)
        self.assertEqual(calls, [self.output, self.final, self.final, self.output])
        self.assertEqual(len(original.__notes__), 2)
        self.assertTrue((self.partial / "receipt.pending").is_file())
        self._recover()

    def test_sqlite_full_at_transfer_commit(self):
        self.finish()
        connect = sqlite3.connect
        failures = []

        class Limited(sqlite3.Connection):
            def commit(db):
                state = json.loads(db.execute("SELECT state FROM archive_transfer").fetchone()[0])
                fail_download = not failures and state["offset"] and not state["receipt"]
                fail_receipt = len(failures) == 1 and state["receipt"]
                if fail_download or fail_receipt:
                    failures.append(state)
                    error = sqlite3.OperationalError("database or disk is full")
                    error.sqlite_errorcode = sqlite3.SQLITE_FULL
                    raise error
                super().commit()

        def limited(path, *args, **kwargs):
            if path == self.client.uri:
                kwargs["factory"] = Limited
            return connect(path, *args, **kwargs)

        with patch.object(sqlite3, "connect", limited):
            for attempt in (0, 1):
                with self.assertRaises(OSError) as exc:
                    self.transfer()
                self.assertEqual(exc.exception.errno, errno.ENOSPC)
                self.assertEqual(len(failures), attempt + 1)
                self.assertFalse(self.final.exists())
                with closing(connect(self.path)) as db:
                    saved = json.loads(db.execute("SELECT state FROM archive_transfer").fetchone()[0])
                self.assertIsNone(saved["receipt"])
                self.assertEqual(saved["offset"], failures[0]["offset"] if attempt else 0)
                self.assertEqual((self.partial / "progress.json").exists(), bool(attempt))
        self.assertTrue((self.partial / "receipt.pending").is_file())
        self._recover()

    def test_lost_blocks_still_consume_guard_reservation(self):
        from types import SimpleNamespace
        from audit.pod_session import Blocked, MeteredSSH, Portion, Window
        from audit.pod_session_limits import exchange
        from wdv3_server import inference_export as wire

        self.finish()
        part = Portion(self.client.session, self.spec.plan, self.ref, archive_bytes=2 << 20)
        up, down = exchange(archive=part.archive_bytes)
        control_up, control_down = exchange()
        # Two archive attempts, two health/result pairs before and one after.
        plan = SimpleNamespace(upload_bytes=2*up + 6*control_up, download_bytes=2*down + 6*control_down)
        guard = SimpleNamespace(part=part, lease=self, plan=plan, report=dict(upload=0, download=0),
                                checkpoint=lambda: None, left=lambda: 30)
        guard.reserve = lambda sent, received: Window.reserve(guard, sent, received)
        self.client.transport = MeteredSSH(**asdict(self.client.transport), guard=guard, owner=self,
                                           client=self.client, portion=part)
        blocks = wire.blocks
        offsets = []

        def broken(path, size, offset):
            offsets.append(offset)
            for i, packet in enumerate(blocks(path, size, offset)):
                if len(offsets) == 1 and i == 1:
                    yield packet[:-1]
                    return
                yield packet

        with patch.object(wire, "blocks", broken):
            with self.assertRaises(ConnectionError):
                self.transfer()
            self.assertEqual(guard.report["download"], down + 2*control_down)
            self.assertFalse((self.partial / "progress.json").exists())
            receipt = self.transfer()
        self.assertEqual(offsets, [0, 0])
        self.assertEqual(guard.report, dict(upload=plan.upload_bytes, download=plan.download_bytes))
        measured = sum(map(len, blocks(self.final / "archive.jsonl", receipt["link"]["size"], 0)))
        self.assertEqual(receipt["traffic"], measured)
        with patch.object(SSHTransport, "response") as network, self.assertRaises(Blocked):
            with self.client.transport.response("GET", "/v1/jobs/" + receipt["job"] + "/archive", "", (), 0, 10):
                self.fail("over-budget transfer")
        network.assert_not_called()
        self.assertEqual(self.starts, 1)

    def test_sqlite_scratch_full(self):
        self.finish()
        connect = sqlite3.connect
        def limited(path, *args, **kwargs):
            db = connect(path, *args, **kwargs)
            if isinstance(path, Path) and path.is_relative_to(self.partial):
                db.execute("PRAGMA max_page_count=1").fetchone()
            return db
        with patch.object(sqlite3, "connect", limited), self.assertRaises(OSError) as exc:
            self.transfer()
        self.assertEqual(exc.exception.errno, errno.ENOSPC)
        self.assertFalse(self.final.exists())
        self.assertFalse((self.partial / "receipt.pending").exists())
        self.assertEqual(self.transfer()["status"], "imported")
        self.assertEqual(self.starts, 1)


class Archive(_Attacks, _Fixture):

    def test_early_then_atomic_import(self):
        caption = first_caption(self.client, self.ref)
        route = f"/v1/jobs/{caption['job_id']}/first-caption"
        self.assertEqual(self.api.get(route).status_code, 401)
        self.assertEqual(self.api.get("/v1/jobs/" + "f"*32 + "/first-caption",
                                     headers={"Authorization": "Bearer " + TOKEN}).status_code, 404)
        self.assertEqual(caption["caption"], "bow")
        self.assertEqual(self.call("status")["completed"], 1)
        self.assertFalse(self.release.is_set())
        with self.assertRaises(pod_client.Denied):
            first_caption(pod_client.PodClient(self.path, replace(self.client.session, role="search"),
                                               self, self.client.transport), self.ref)
        self.finish()
        result = self.transfer()
        self.assertEqual([r["end"] for r in result["ranges"]], [16, 17])
        self.assertEqual((result["reserved_cost"], result["parity"]), (10, "pending"))
        self.assertEqual(result, self.transfer())
        self.active_guard = False
        self.assertEqual(first_caption(self.client, self.ref), caption)
        self.assertEqual(self.starts, 1)
        with (self.final / "archive.jsonl").open("r+b") as stream:
            stream.write(b"!")
        self.active_guard = True
        with self.assertRaises(pod_client.Denied):
            self.transfer()

    def test_lost_remote_journal_after_receipt_before_rename(self):
        self.finish()
        with patch.object(Path, "rename", side_effect=OSError), self.assertRaises(OSError):
            self.transfer()
        self.assertFalse(self.final.exists())
        with patch.object(self.client, "ready", return_value=False), self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.transfer()["status"], "imported")
        self.assertEqual(self.starts, 1)

    def test_archive_block_tampering(self):
        self.finish()
        from wdv3_server import inference_export
        original = inference_export.blocks

        def damaged(*args):
            first = next(original(*args))
            yield first[:16] + bytes(b ^ 1 for b in first[16:48]) + first[48:]

        with patch.object(inference_export, "blocks", damaged), self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.transfer()["status"], "imported")
        self.assertEqual(self.starts, 1)

    def test_wire_eof_resumes_confirmed_prefix_only(self):
        from wdv3_server import inference_export as wire
        self.finish()
        original = wire.blocks
        offsets = []

        def truncated(path, size, offset):
            offsets.append(offset)
            for n, packet in enumerate(original(path, size, offset)):
                if offset == 0 and n < 16:
                    yield packet
                else:
                    yield packet[:wire.FRAME.size-1] if offset == 0 else packet[:-1]
                    return

        with patch.object(wire, "blocks", truncated):
            for _ in range(2):
                with self.assertRaises(ConnectionError):
                    self.transfer()
                self.assertFalse(self.final.exists())
        self.assertEqual(offsets, [0, 1 << 20])
        read = http.client.HTTPResponse.read
        def short(response, size=None):
            if response.getheader("Content-Type") == wire.MEDIA and size:
                size = min(size, 17)
            return read(response, size)
        with patch.object(http.client.HTTPResponse, "read", short):
            self.assertEqual(self.transfer()["status"], "imported")
        self.assertEqual(self.starts, 1)

    def test_bad_header_or_complete_corrupt_body_is_permanent(self):
        from wdv3_server import inference_export as wire
        self.finish()
        original = wire.blocks
        for pos in (0, wire.FRAME.size):
            def damage(*args):
                pkt = bytearray(next(original(*args)))
                pkt[pos] ^= 1
                yield bytes(pkt)
            with patch.object(wire, "blocks", damage), self.assertRaises((pod_client.Denied, zlib.error)):
                self.transfer()
        self.assertFalse(self.final.exists())
        self.assertEqual(self.starts, 1)

    def test_checkpoint_lost_ack_and_disk(self):
        self.finish()
        original = pod_archive._checkpoint
        def drop(*args):
            original(*args)
            raise ConnectionResetError
        with patch.object(pod_archive, "_checkpoint", drop), self.assertRaises(ConnectionResetError):
            self.transfer()
        self.assertFalse(self.final.exists())
        with patch.object(pod_archive, "check_space", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.transfer()
        self.active_guard = False
        with self.assertRaises(pod_client.Denied):
            self.transfer()
        self.active_guard = True
        with patch.object(pod_archive, "receive", wraps=pod_archive.receive) as resume:
            result = self.transfer()
            self.assertEqual(resume.call_args.args[3], 1 << 20)
        self.assertEqual((self.starts, result["reserved_cost"]), (1, 10))

    def test_rollback_and_loss(self):
        self.finish()
        with patch.object(pod_archive, "_receipts", side_effect=OSError), self.assertRaises(OSError):
            self.transfer()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE archive_transfer SET state=?", (pod_client.canonical(dict(offset=0,
                prefix=hashlib.sha256().hexdigest(), traffic=0, receipt=None)),))
        with self.assertRaises(pod_client.Denied):
            self.transfer()
        self.assertFalse(self.final.exists())
        self.path.unlink()
        with self.assertRaises(sqlite3.OperationalError):
            self.transfer()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.starts, 1)


if __name__ == "__main__":
    unittest.main()
