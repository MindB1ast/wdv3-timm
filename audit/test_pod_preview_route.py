"""Real search ASGI, staging, publication and journal; synthetic model output."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from wdv3_server import inference, journal, report_preview as wire, report_preview_route as route
from wdv3_server.contract import PROTOCOL, Plan, digest
from wdv3_server.manifest import LIMITS, Memory, Original
from wdv3_server.prepare import identity


BEARER = "b" * 64
PREVIEW = "a" * 64
KEY = b"k" * 32
AUTH = {"Authorization": "Bearer " + BEARER}
HEADERS = {**AUTH, "X-WDV3-Preview": PREVIEW}


def available():
    return Memory(2 << 30, 0)


def stalled_decoder(signal, *args):
    """Run in the real spawned process, inside the original's context."""
    def stall(entry, frame, source, *rest):
        if isinstance(source, BytesIO) and source.read(8) == b"\x89PNG\r\n\x1a\n":
            signal.send_bytes(str(os.getpid()).encode("ascii"))
        sleep(30)

    with patch.object(wire, "_reduce", stall):
        route._produce(*args)


def unclean_exit(*args):
    route._produce(*args)
    # Even a complete, signed buffer is insufficient without successful exit.
    raise SystemExit(7)


class PreviewRoute(unittest.TestCase):
    def setUp(self):
        out = BytesIO()
        with Image.frombytes("RGB", (400, 400), Random(7).randbytes(400 * 400 * 3)) as image:
            image.save(out, "PNG")
        self.raw = out.getvalue()
        entry = Original("1" * 32, sha256(self.raw).hexdigest(), len(self.raw), "png", 400, 400)
        facts = identity(BytesIO(self.raw), entry, available)
        self.entry = entry
        self.images = {entry.ref: self.raw}
        frame = wire.Frame(entry.ref, digest("frame"), entry.image_sha256, facts["pixel_sha256"], 400, 400)
        self.configure((entry,), (frame,))

    def configure(self, entries, frames):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "journal"
        profiles = ({"name": "synthetic"},)
        plan = Plan(PROTOCOL, "d" * 32, 1, "search", "search", digest("seal"),
                    tuple(e.commitment for e in entries), (len(entries),), digest(profiles),
                    LIMITS, digest("v"), digest("labels"))
        self.plan = plan
        grant = dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1,
                     role="search", plans=[plan.sha256])
        self.jid = journal.initialize(path, (plan,), grant)
        self.selection = wire.Selection(plan.sha256, plan.split_sha256, digest("id"), digest("split"),
                                        digest("search"), digest("manifest"), digest("run"), frames)
        self.before = wire.BeforeReplay(plan.sha256, plan.split_sha256, digest("id"), digest("split"),
                                        digest("search"), frames)
        self.revoked = Event()
        self.inferred = Event()
        self.options = dict(spec=inference.Inference(plan, entries, profiles), path=path, token=BEARER,
                            grants=grant, journal_id=self.jid, available=available, environment_probe=object,
                            settings={}, workspace=Memory(1, 1), directory=root / "archive",
                            selection=self.selection, key=KEY, preview_token=PREVIEW, revoked=self.revoked)

    def mixed_frames(self):
        entries = [self.entry]
        frames = list(self.selection.frames)
        for i, (width, height) in enumerate(((13, 9), (270, 183)), 2):
            out = BytesIO()
            pixels = Random(i).randbytes(width * height * 3)
            with Image.frombytes("RGB", (width, height), pixels) as image:
                image.save(out, "PNG")
            raw = out.getvalue()
            entry = Original(str(i) * 32, sha256(raw).hexdigest(), len(raw), "png", width, height)
            facts = identity(BytesIO(raw), entry, available)
            self.images[entry.ref] = raw
            entries.append(entry)
            frames.append(wire.Frame(entry.ref, digest(entry.ref), entry.image_sha256,
                                     facts["pixel_sha256"], width, height))
        self.configure(tuple(entries), tuple(frames))

    def start(self, *, disconnect=False, **changes):
        def series(spec, settings, workspace, free, upload, pins, directory, out, progress, *args, **kwargs):
            for index, entry in enumerate(spec.entries, 1):
                with upload(entry.ref) as stream:
                    self.assertEqual(stream.read(), self.images[entry.ref])
                out.write('{"synthetic":true}\n')
                progress(index)
            self.inferred.set()

        self.enterContext(patch.object(inference, "_series", side_effect=series))
        app = route.create_search_app(**dict(self.options, **changes))
        self.queue = app.state.journal
        self.chunks = []

        async def observe(scope, receive, send):
            async def record(message):
                if (scope.get("path", "").endswith("/report-preview")
                        and message["type"] == "http.response.body" and message.get("more_body")):
                    self.chunks.append(len(message["body"]))
                    if disconnect:
                        raise BrokenPipeError
                await send(message)
            await app(scope, receive, record)

        self.client = self.enterContext(TestClient(observe, raise_server_exceptions=not disconnect))
        for ref, raw in self.images.items():
            response = self.client.put("/v1/inputs/" + ref, content=raw,
                                       headers={**AUTH, "X-Plan-Sha256": self.plan.sha256})
            self.assertEqual(response.status_code, 204)
        response = self.client.post("/v1/jobs", json=self.plan.request(self.jid),
                                    headers={**AUTH, "Idempotency-Key": "f" * 32})
        self.assertEqual(response.status_code, 200)
        self.job = response.json()["job_id"]
        self.base = "/v1/jobs/" + self.job
        self.url = self.base + "/report-preview"

    def completed(self):
        end = monotonic() + 15
        while monotonic() < end:
            state = self.client.get(self.base, headers=AUTH).json()["state"]
            if state not in ("queued", "running"):
                break
            sleep(.01)
        self.assertEqual(state, "completed")
        self.assertEqual(list(self.queue.staging.path.iterdir()), [])
        link = self.client.get(self.base + "/result", headers=AUTH).json()["result"]
        self.assertEqual(link["archive"], self.plan.sha256)
        archive = self.options["directory"] / (self.plan.sha256 + ".jsonl")
        self.assertEqual(sha256(archive.read_bytes()).hexdigest(), link["sha256"])

    def test_mixed_sizes_reuse_one_input_buffer_without_stale_tail(self):
        self.mixed_frames()
        ctx = multiprocessing.get_context("spawn")
        buffers = []
        allocate = ctx.RawArray

        def capture(kind, size):
            buf = allocate(kind, size)
            if size != wire.MAX_PACKAGE:
                buffers.append(buf)
            return buf

        self.enterContext(patch.object(ctx, "RawArray", capture))
        self.start()
        self.completed()
        response = self.client.get(self.url, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        expected = wire.produce(self.selection, plan=self.plan, grant=self.options["grants"],
                                entries=self.options["spec"].entries, key=KEY, available=available,
                                open_original=lambda ref: BytesIO(self.images[ref]))
        self.assertEqual(response.content, expected)
        self.assertEqual([len(buf) for buf in buffers], [max(map(len, self.images.values()))])
        self.assertEqual(bytes(buffers[0]), bytes(len(buffers[0])))

    def deny_preview_ram(self, after):
        opened = []
        denied = Event()
        original = route.Uploads.open

        def observe(store, ref):
            if self.inferred.is_set():
                opened.append(ref)
            return original(store, ref)

        def probe():
            if self.inferred.is_set() and len(opened) >= after:
                denied.set()
                return Memory(0, 0)
            return available()

        self.enterContext(patch.object(route.Uploads, "open", observe))
        self.start(available=probe)
        self.completed()
        self.assertTrue(denied.is_set())
        self.assertEqual(opened, [frame.ref for frame in self.selection.frames[:after]])
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)

    def test_ram_refusal_before_any_shared_allocation(self):
        ctx = multiprocessing.get_context("spawn")
        with patch.object(ctx, "RawArray", wraps=ctx.RawArray) as allocate:
            self.deny_preview_ram(after=0)
            allocate.assert_not_called()

    def test_ram_refusal_before_second_staged_read(self):
        self.mixed_frames()
        self.deny_preview_ram(after=1)

    def test_operator_only_single_claim_and_exact_binary_response(self):
        self.start()
        self.completed()
        for headers in ({}, {"X-WDV3-Preview": PREVIEW}, AUTH,
                        {**AUTH, "X-WDV3-Preview": BEARER}, {**AUTH, "X-WDV3-Preview": PREVIEW.upper()},
                        [*HEADERS.items(), ("X-WDV3-Preview", PREVIEW)]):
            self.assertIn(self.client.get(self.url, headers=headers).status_code, (401, 403))
        self.assertEqual(self.client.get(self.url + "?ref=1", headers=HEADERS).status_code, 400)
        self.assertEqual(self.client.request("GET", self.url, headers=HEADERS, content=b"x").status_code, 400)
        other = self.url.replace(self.job, "0" * 32)
        self.assertEqual(self.client.get(other, headers=HEADERS).status_code, 409)

        gate = Barrier(2)

        def download(_):
            gate.wait(timeout=3)
            return self.client.get(self.url, headers=HEADERS)

        with ThreadPoolExecutor(2) as pool:
            responses = sorted(pool.map(download, range(2)), key=lambda r: r.status_code)
        self.assertEqual([r.status_code for r in responses], [200, 409])
        response = responses[0]
        self.assertEqual(response.headers["content-type"], "application/octet-stream")
        self.assertEqual(response.headers["content-length"], str(len(response.content)))
        self.assertNotIn("transfer-encoding", response.headers)
        self.assertEqual(response.headers["cache-control"], "no-store")
        expected = wire.produce(self.selection, plan=self.plan, grant=self.options["grants"],
                                entries=(self.entry,), key=KEY, available=available,
                                open_original=lambda ref: BytesIO(self.raw))
        self.assertGreater(len(expected), 64 << 10)
        self.assertEqual(response.content, expected)
        self.assertEqual(self.chunks, [64 << 10, len(expected) - (64 << 10)])
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)

    def test_before_replay_uses_its_own_authenticated_header(self):
        self.start(selection=self.before)
        self.completed()
        response = self.client.get(self.url, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        expected = wire.produce(self.before, plan=self.plan, grant=self.options["grants"],
                                entries=(self.entry,), key=KEY, available=available,
                                open_original=lambda ref: BytesIO(self.raw))
        self.assertEqual(response.content, expected)
        self.assertTrue(response.content.startswith(self.before.header()))
        self.assertFalse(response.content.startswith(self.selection.header()))

    def test_disconnect_consumes_claim(self):
        self.start(disconnect=True)
        self.completed()
        self.client.get(self.url, headers=HEADERS)
        self.assertEqual(self.chunks, [64 << 10])
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)
        self.assertEqual(self.chunks, [64 << 10])

    def test_replaced_journal_receipt_denies_download(self):
        self.start()
        self.completed()
        original = self.queue.read(self.job, result=True)
        link = json.loads(original)["result"]
        forged = journal.encode_result(self.job, self.plan.sha256, dict(link, sha256=digest("other")))
        with self.queue.transaction() as db:
            db.execute("UPDATE jobs SET result=? WHERE id=?", (forged, self.job))
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)
        self.assertEqual(self.chunks, [])
        with self.queue.transaction() as db:
            db.execute("UPDATE jobs SET result=? WHERE id=?", (original, self.job))
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 200)

    def test_running_then_revoked(self):
        entered, release = Event(), Event()
        original = route._prepare

        def hold(*args):
            packet = original(*args)
            entered.set()
            release.wait(5)
            return packet

        self.enterContext(patch.object(route, "_prepare", side_effect=hold))
        self.start()
        try:
            self.assertTrue(entered.wait(10))
            self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)
        finally:
            release.set()
        self.completed()
        self.revoked.set()
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)

    def test_stalled_preparation_cannot_hold_archive_or_publish_late(self):
        release, finished = Event(), Event()

        def stalled(*args):
            try:
                release.wait(5)
                return b"late"
            finally:
                finished.set()

        self.enterContext(patch.object(route, "_prepare", side_effect=stalled))
        try:
            self.start(timeout=.2)
            self.completed()
            self.assertFalse(finished.is_set())
        finally:
            release.set()
        self.assertTrue(finished.wait(2))
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)

    def stalled_child(self, *, stop):
        ctx = multiprocessing.get_context("spawn")
        killing, release = Event(), Event()
        kill = ctx.Process.kill

        def delayed_kill(worker):
            killing.set()
            release.wait(5)
            kill(worker)

        self.enterContext(patch.object(ctx.Process, "kill", delayed_kill))
        receiver, sender = ctx.Pipe(duplex=False)
        self.addCleanup(receiver.close)
        self.addCleanup(sender.close)
        self.enterContext(patch.object(route, "_produce", partial(stalled_decoder, sender)))
        self.start(timeout=30 if stop else 5)
        self.assertTrue(receiver.poll(5))
        self.assertNotEqual(int(receiver.recv_bytes(32)), os.getpid())
        sender.close()
        try:
            if stop:
                started = monotonic()
                self.queue.stop.set()
            self.completed()
            if stop:
                self.assertLess(monotonic() - started, 2)
            # Journal has already unlinked staging, even on Windows, while
            # the real decoder is still alive and termination unconfirmed.
            self.assertTrue(killing.wait(2))
            self.assertFalse(receiver.poll())
            self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)
        finally:
            release.set()
        self.assertTrue(receiver.poll(2))
        with self.assertRaises(EOFError):
            receiver.recv_bytes()

    def test_stop_during_real_child_decode(self):
        self.stalled_child(stop=True)

    def test_timeout_during_real_child_decode(self):
        self.stalled_child(stop=False)

    def test_failed_child_exit_discards_even_a_signed_packet(self):
        self.enterContext(patch.object(route, "_produce", unclean_exit))
        self.start()
        self.completed()
        self.assertEqual(self.client.get(self.url, headers=HEADERS).status_code, 409)

    def test_bad_pixels_preserve_archive_without_retry_or_details(self):
        other = BytesIO()
        with Image.new("RGB", (400, 400), "red") as image:
            image.save(other, "PNG")
        raw = other.getvalue()
        entry = replace(self.entry, image_sha256=sha256(raw).hexdigest(), size=len(raw))
        pixels = identity(BytesIO(raw), entry, available)["pixel_sha256"]
        self.assertNotEqual(pixels, self.selection.frames[0].pixel_sha256)
        frame = replace(self.selection.frames[0], pixel_sha256=pixels)
        self.start(selection=replace(self.selection, frames=(frame,)))
        self.completed()
        for _ in range(2):
            response = self.client.get(self.url, headers=HEADERS)
            self.assertEqual(response.status_code, 409)
            self.assertNotIn(self.entry.ref, response.text)

    def test_invalid_operator_contract(self):
        tag = replace(self.plan, role="tag", partition="ordinary", split_sha256=None)
        zero = replace(self.selection.frames[0], pixel_sha256="0" * 64)
        unknown = replace(self.selection.frames[0], ref="2" * 32)
        for selection in (self.selection, self.before):
            for change in (dict(frames=(zero,)), dict(frames=(unknown,)),
                           dict(plan_sha256=digest("other")), dict(sealed_manifest_sha256=digest("other"))):
                with self.assertRaises(ValueError):
                    route.create_search_app(**dict(self.options, selection=replace(selection, **change)))
        for changes in (dict(spec=replace(self.options["spec"], plan=tag)),
                        dict(grants=dict(self.options["grants"], role="evaluate")),
                        dict(key=bytes.fromhex(PREVIEW)), dict(key=bytes.fromhex(BEARER)),
                        dict(preview_token=BEARER), dict(preview_token=PREVIEW.upper()),
                        dict(preview_token=PREVIEW[:-1]), dict(timeout=float("inf"))):
            with self.assertRaises(ValueError):
                route.create_search_app(**dict(self.options, **changes))
