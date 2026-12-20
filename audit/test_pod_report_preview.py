"""Detached, synthetic search export; no service, rental or Stop involved."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

from PIL import Image

from manager import optimizer_data as data, pod_report_preview as manager
from manager.optimizer_contract import digest
from wdv3_server import report_preview as wire
from wdv3_server.contract import PROTOCOL, Plan
from wdv3_server.manifest import LIMITS, Memory, Original, schedule

from . import test_cohort_visual_package as fixture
from .cohort_visual_package import _receipt
from .cohort_visual_report import _preview
from .test_cohort_visual_report import image


KEY = b"k" * 32


def authorization(entries, seal):
    plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", seal,
                tuple(e.commitment for e in entries), schedule(entries),
                digest("profiles"), LIMITS, digest("versions"), digest("vocabulary"))
    grant = dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1,
                 role="search", plans=[plan.sha256])
    return dict(plan=plan, grant=grant)


def signed(body):
    signer = wire.authenticator(KEY)
    signer.update(body)
    return body + signer.digest()


class ReportPreview(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "batch"
        out = BytesIO()
        with Image.new("RGB", (1600, 800), "red") as source:
            source.paste("blue", (800, 0, 1600, 800))
            exif = Image.Exif()
            exif[274], exif[270] = 6, "private-metadata"
            source.save(out, "JPEG", exif=exif)
        self.raw = out.getvalue()
        self.name = "private/path"
        self.facts = data.image_identity(self.raw)
        entry = Original("1" * 32, self.facts["image_sha256"], len(self.raw), "jpg", 1600, 800)
        self.entries = (entry,)
        self.auth = authorization(self.entries, digest("seal"))
        self.region = wire.Region(digest("eye"), (410, 1110, 510, 1200))
        self.frame = wire.Frame(entry.ref, digest(self.name), regions=(self.region,), **self.facts)
        self.selection = wire.Selection(self.auth["plan"].sha256, digest("seal"), digest("id"),
                                        digest("split"), digest("snapshot"), digest("manifest"),
                                        digest("run"), (self.frame,))
        self.approved = manager.Approval(self.selection, (self.name,), frozenset([entry.image_sha256]))

    def produce(self, selection=None, **changes):
        options = dict(**self.auth, entries=self.entries, key=KEY,
                       open_original=lambda ref: BytesIO(self.raw),
                       available=lambda: Memory(2 << 30, 0))
        return wire.produce(selection or self.selection, **dict(options, **changes))

    def test_db_selection_and_cohort_handoff(self):
        # Reuse the real disposable catalog and completed optimizer attempts;
        # stand in only for live pod authorization and its environment probe.
        case = fixture.VisualPackage()
        self.addCleanup(case.doCleanups)
        case.setUp()
        pins = case.sources
        access = data.AccessContext("queue", pins.split, pins.run_id)
        with case.catalog.open() as db:
            db.execute("BEGIN")
            rows = data._eligible_frames(db, pins.split, "search")
            originals = {ref: image(int(f["id"].split("/")[-1].split(".")[0])) for f, ref in rows}
            entries = tuple(Original(ref, f["image_sha256"], len(originals[ref]), "png", 80, 60)
                            for f, ref in rows)
            auth = authorization(entries, data._split(db, pins.split)["manifest_digest"])
            options = dict(**auth, node_sha256=digest("node"), search_environment=object(),
                           split_sha256=pins.split_sha256, search_sha256=pins.search_sha256,
                           manifest_sha256=pins.manifest_sha256, run_sha256=pins.run_sha256)
            frame, ref = rows[0]
            closed = data._frames(db, pins.split, "closed")[0][1]
            with patch.object(manager.pod_preparation, "authorize_search", return_value=entries) as check:
                args = db, access, object(), ()
                with self.assertRaises(ValueError):
                    manager.approve(*args, selected={closed: ()}, **options)
                approved = manager.approve(*args, selected={ref: ()}, **options)
                self.assertEqual(check.call_count, 2)
        opened = []

        def load(handle):
            opened.append(handle)
            return BytesIO(originals[handle])

        packet = self.produce(approved.selection, **auth, entries=entries, open_original=load)
        self.assertEqual(opened, [ref])
        for value in (closed, rows[1][1], "private/", "closed"):
            self.assertNotIn(value.encode(), packet)
        pin = manager.save(self.path, packet, approved=approved, key=KEY)
        journal = manager.journal_pin(approved=approved, package_sha256=pin)
        result = manager.reload(self.path, approved=approved, key=KEY, package_sha256=pin)
        sources = replace(pins, previews_sha256=result["previews_sha256"], journal_sha256=journal)
        options = dict(approved=approved, key=KEY, package_sha256=pin)
        result = manager.for_source_pins(self.path, sources=sources, **options)
        receipt = _receipt(sources, pins.final_sha256, result["preview_records"], {}, [])
        self.assertEqual(list(receipt["previews"]), [frame["id"]])
        self.assertTrue(_preview(result["previews"][frame["id"]], receipt["previews"][frame["id"]], frame))
        for field in ("run_id", "split", "manifest_sha256", "split_sha256", "search_sha256",
                      "run_sha256", "journal_sha256", "previews_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                manager.for_source_pins(self.path, sources=replace(sources, **{field: digest("other")}),
                                        **options)

        # Validly signed packages with identical projected JPEGs. Neither
        # the projection alone nor the other batch's own journal suffices.
        original, = approved.selection.frames
        changed = replace(original, regions=(wire.Region(digest("eye"), (1, 2, 20, 30)),))
        for selection in (replace(approved.selection, run_id_sha256=digest("second-run")),
                          replace(approved.selection, frames=(changed,))):
            other = replace(approved, selection=selection)
            new_packet = self.produce(selection, **auth, entries=entries, open_original=load)
            new_pin = manager.save(self.path, new_packet, approved=other, key=KEY)
            new_options = dict(approved=other, key=KEY, package_sha256=new_pin)
            self.assertEqual(manager.reload(self.path, **new_options)["previews_sha256"],
                             sources.previews_sha256)
            with self.assertRaises(ValueError):
                manager.for_source_pins(self.path, sources=sources, **new_options)
            if selection.run_id_sha256 != approved.selection.run_id_sha256:
                new_journal = manager.journal_pin(approved=other, package_sha256=new_pin)
                with self.assertRaises(ValueError):
                    manager.for_source_pins(self.path, sources=replace(sources, journal_sha256=new_journal),
                                            **new_options)

        # Same approved geometry and report bytes, different authenticated file.
        new_key = b"j" * 32
        repacked = self.produce(approved.selection, **auth, entries=entries,
                                open_original=load, key=new_key)
        new_pin = manager.save(self.path, repacked, approved=approved, key=new_key)
        self.assertNotEqual(new_pin, pin)
        with self.assertRaises(ValueError):
            manager.for_source_pins(self.path, sources=sources, approved=approved,
                                    package_sha256=new_pin, key=new_key)

    def test_before_replay_requires_a_separate_persisted_binding(self):
        case = fixture.VisualPackage()
        self.addCleanup(case.doCleanups)
        case.setUp()
        pins = case.sources
        access = data.AccessContext("queue", pins.split, pins.run_id)
        with case.catalog.open() as db:
            db.execute("BEGIN")
            rows = data._eligible_frames(db, pins.split, "search")
            originals = {ref: image(int(Path(f["id"]).stem)) for f, ref in rows}
            entries = tuple(Original(ref, f["image_sha256"], len(originals[ref]), "png", 80, 60)
                            for f, ref in rows)
            auth = authorization(entries, data._split(db, pins.split)["manifest_digest"])
            with patch.object(manager.pod_preparation, "authorize_search", return_value=entries):
                approved = manager.approve_before_replay(
                    db, access, object(), (), **auth, selected={rows[0][1]: ()},
                    node_sha256=digest("node"), search_environment=object(),
                    split_sha256=pins.split_sha256, search_sha256=pins.search_sha256)
        scope = approved.selection
        self.assertIs(type(scope), wire.BeforeReplay)
        self.assertIn(b"pod-report-before-replay-v1", approved.header())
        self.assertNotIn(pins.run_sha256.encode(), approved.header())
        self.assertNotIn(pins.manifest_sha256.encode(), approved.header())
        packet = self.produce(scope, **auth, entries=entries, open_original=lambda ref: BytesIO(originals[ref]))
        pin = manager.save(self.path, packet, approved=approved, key=KEY)
        initial = manager.journal_pin(approved=approved, package_sha256=pin)
        read = dict(approved=approved, key=KEY, package_sha256=pin)
        projection = manager.reload(self.path, **read)["previews_sha256"]
        replay = manager.ReplayPins(pins.split, pins.run_id, pins.split_sha256, pins.search_sha256,
                                    pins.manifest_sha256, pins.run_sha256)
        records = []

        def append(binding):
            records.append(binding)
            return True

        write = dict(approved=approved, package_sha256=pin, preview_journal_sha256=initial,
                     previews_sha256=projection, replay=replay, manifest=case.inputs["manifest"],
                     run=case.inputs["run"], record_bound=append)
        for field in ("run_id", "split", "split_sha256", "search_sha256", "manifest_sha256", "run_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                manager.bind_replay(**(write | dict(replay=replace(replay, **{field: digest("foreign")}))))
        for changes in (dict(package_sha256=digest("repacked")), dict(preview_journal_sha256=digest("other")),
                        dict(previews_sha256="0" * 64), dict(record_bound=lambda row: False),
                        dict(other_journal_sha256="0" * 64),
                        dict(run=dict(write["run"], complete=False)),
                        dict(manifest=dict(write["manifest"], profiles={}))):
            with self.assertRaises(ValueError):
                manager.bind_replay(**(write | changes))
        for change in (dict(manifest_sha256=digest("unrelated")), dict(complete=False), dict(part="closed")):
            unrelated = dict(write["run"], **change)
            with self.assertRaises(ValueError):
                manager.bind_replay(**(write | dict(run=unrelated,
                                                    replay=replace(replay, run_sha256=digest(unrelated)))))
        self.assertEqual(records, [])
        bound = manager.bind_replay(**write)
        self.assertEqual(records, [bound])
        self.assertNotEqual(bound.sha256, initial)
        sources = replace(pins, journal_sha256=bound.sha256, previews_sha256=projection)
        with patch.object(manager, "bind_replay", side_effect=AssertionError):
            result = manager.for_source_pins(self.path, **read, sources=sources, replay_binding=records[0])
            self.assertEqual(digest(result["preview_records"]), projection)
            for record, source in (
                (None, sources), (bound, replace(sources, journal_sha256=initial)),
                (bound, replace(sources, run_id="different")),
                (bound, replace(sources, manifest_sha256=digest("other"))),
                (bound, replace(sources, run_sha256=digest("other"))),
                (replace(bound, preview_journal_sha256=digest("different")), sources),
                (replace(bound, replay=replace(replay, run_sha256=digest("different"))),
                 replace(sources, run_sha256=digest("different"))),
            ):
                with self.assertRaises(ValueError):
                    manager.for_source_pins(self.path, **read, sources=source, replay_binding=record)

        other_journal = digest("verified trace")
        combined = manager.bind_replay(**write, other_journal_sha256=other_journal)
        combined_sources = replace(sources, journal_sha256=combined.sha256, evidence_sha256=digest("trace"))
        manager.for_source_pins(self.path, **read, sources=combined_sources, replay_binding=combined,
                                other_journal_sha256=other_journal)
        with self.assertRaises(ValueError):
            manager.for_source_pins(self.path, **read, sources=combined_sources, replay_binding=combined,
                                    other_journal_sha256=digest("other trace"))
        with self.assertRaises(ValueError):
            manager.journal_pin(approved=approved, package_sha256=pin, other_journal_sha256=other_journal)

        # A genuine second preview with identical images and its own valid
        # first journal still cannot be linked to the first optimizer run.
        other = replace(approved, selection=replace(scope, run_id_sha256=digest("second")))
        packet = self.produce(other.selection, **auth, entries=entries,
                              open_original=lambda ref: BytesIO(originals[ref]))
        second = manager.save(self.path, packet, approved=other, key=KEY)
        journal = manager.journal_pin(approved=other, package_sha256=second)
        with self.assertRaises(ValueError):
            manager.bind_replay(**(write | dict(approved=other, package_sha256=second,
                                                preview_journal_sha256=journal)))
        self.assertEqual(records, [bound, combined])

    def test_no_zero_or_partial_scope_pins(self):
        legacy = self.selection
        early = wire.BeforeReplay(legacy.plan_sha256, legacy.sealed_manifest_sha256,
                                  legacy.run_id_sha256, legacy.split_sha256,
                                  legacy.search_sha256, legacy.frames)
        for selection in (legacy, early):
            for field in ("plan_sha256", "sealed_manifest_sha256", "run_id_sha256",
                          "split_sha256", "search_sha256"):
                with self.assertRaises(ValueError):
                    replace(selection, **{field: "0" * 64}).header()
        for value in (None, "", "0" * 64):
            for field in ("manifest_sha256", "run_sha256"):
                with self.assertRaises(ValueError):
                    replace(legacy, **{field: value}).header()

    def test_oriented_full_frame_and_separate_original_geometry(self):
        packet = self.produce()
        for private in (self.raw, b"private-metadata", self.name.encode()):
            self.assertNotIn(private, packet)
        with patch.object(data, "image_identity", side_effect=AssertionError):
            pin = manager.save(self.path, packet, approved=self.approved, key=KEY)
            result = manager.reload(self.path, approved=self.approved, key=KEY, package_sha256=pin)
        self.assertEqual(result["regions"][self.name], (self.region,))
        self.assertEqual(result["previews_sha256"], digest(result["preview_records"]))
        with Image.open(BytesIO(result["previews"][self.name])) as preview:
            self.assertEqual(preview.size, (320, 640))
            self.assertFalse(preview.getexif())
            self.assertGreater(preview.getpixel((160, 10))[0], 240)
            self.assertGreater(preview.getpixel((160, 630))[2], 240)

    def test_refusal_before_read_and_both_identity_checks(self):
        def forbidden(ref):
            self.fail("unauthorized source read")

        with self.assertRaises(ValueError):
            self.produce(grant=dict(self.auth["grant"], generation=2), open_original=forbidden)
        closed = replace(self.auth["plan"], role="evaluate", partition="closed")
        with self.assertRaises(ValueError):
            self.produce(replace(self.selection, plan_sha256=closed.sha256), plan=closed,
                         grant=dict(self.auth["grant"], role="evaluate", plans=[closed.sha256]),
                         open_original=forbidden)
        for frame in (replace(self.frame, ref="2" * 32), replace(self.frame, image_sha256=digest("other")),
                      replace(self.frame, regions=(replace(self.region, bbox=(0, 0, 801, 1)),)),
                      replace(self.frame, regions=(replace(self.region, bbox=(False, 0, 1, 1)),))):
            with self.assertRaises(ValueError):
                self.produce(replace(self.selection, frames=(frame,)), open_original=forbidden)
        for frames in ((), (self.frame,) * 2, (self.frame,) * 101):
            with self.assertRaises(ValueError):
                self.produce(replace(self.selection, frames=frames), open_original=forbidden)
        with self.assertRaises(ValueError):
            self.produce(open_original=lambda ref: BytesIO(self.raw[:-1] + b"x"))
        for frame in (replace(self.frame, pixel_sha256=digest("other")),
                      replace(self.frame, width=1600, height=800, regions=())):
            with self.assertRaises(ValueError):
                self.produce(replace(self.selection, frames=(frame,)))

    def test_incompressible_preview_reduces_again_within_limits(self):
        out = BytesIO()
        with Image.frombytes("RGB", (1280, 1280), Random(42).randbytes(1280 * 1280 * 3)) as source:
            source.save(out, "PNG")
        raw = out.getvalue()
        facts = data.image_identity(raw)
        entry = Original(self.frame.ref, facts["image_sha256"], len(raw), "png", 1280, 1280)
        auth = authorization((entry,), digest("seal"))
        frame = wire.Frame(entry.ref, digest(self.name), **facts)
        selection = replace(self.selection, plan_sha256=auth["plan"].sha256, frames=(frame,))
        approved = replace(self.approved, selection=selection, originals=frozenset([entry.image_sha256]))
        packet = self.produce(selection, **auth, entries=(entry,), open_original=lambda ref: BytesIO(raw))
        payload = packet[len(selection.header()) + 4:-32]
        self.assertIn(payload[0], (1, 2))
        self.assertLessEqual(len(payload), 256 << 10)
        pin = manager.save(self.path, packet, approved=approved, key=KEY)
        result = manager.reload(self.path, approved=approved, key=KEY, package_sha256=pin)
        jpeg = result["previews"][self.name]
        self.assertLessEqual(len(jpeg), 256 << 10)
        with Image.open(BytesIO(jpeg)) as preview:
            self.assertEqual(preview.size, frame.size(payload[0]))

    def test_noisy_batch_reserves_space_for_remaining_frames(self):
        sources, entries, frames = {}, [], []
        names = ("first", "second")
        for index, name in enumerate(names):
            ref = f"{index:032x}"
            out = BytesIO()
            pixels = Random(index).randbytes(512 * 512 * 3)
            with Image.frombytes("RGB", (512, 512), pixels) as source:
                source.save(out, "PNG")
            raw = sources[ref] = out.getvalue()
            facts = data.image_identity(raw)
            entries.append(Original(ref, facts["image_sha256"], len(raw), "png", 512, 512))
            frames.append(wire.Frame(ref, digest(name), **facts))
        auth = authorization(tuple(entries), digest("seal"))
        options = dict(**auth, entries=tuple(entries), open_original=lambda ref: BytesIO(sources[ref]))
        selection = replace(self.selection, plan_sha256=auth["plan"].sha256, frames=tuple(frames))
        approved = manager.Approval(selection, names, frozenset(e.image_sha256 for e in entries))
        overhead = len(selection.header()) + 8 + 32
        limit = 192 << 10
        unrestricted = self.produce(selection, **options)
        self.assertGreater(len(unrestricted) - overhead, limit)
        with patch.object(wire, "MAX_TOTAL", limit):
            packet = self.produce(selection, **options)
            self.assertLessEqual(len(packet) - overhead, limit)
            pin = manager.save(self.path, packet, approved=approved, key=KEY)
            result = manager.reload(self.path, approved=approved, key=KEY, package_sha256=pin)
        self.assertEqual(tuple(result["previews"]), names)
        for jpeg in result["previews"].values():
            with Image.open(BytesIO(jpeg)) as preview:
                self.assertEqual(preview.size, (160, 160))

    def test_offline_pins_mac_and_atomic_failure(self):
        packet = self.produce()
        pin = manager.save(self.path, packet, approved=self.approved, key=KEY)
        altered = [replace(self.selection, **{field: digest("other")}) for field in (
            "plan_sha256", "sealed_manifest_sha256", "run_id_sha256", "split_sha256",
            "search_sha256", "manifest_sha256", "run_sha256")]
        altered.extend(replace(self.selection, frames=(f,)) for f in (
            replace(self.frame, regions=()), replace(self.frame, width=799),
            replace(self.frame, ref="3" * 32), replace(self.frame, pixel_sha256=digest("other")),
            replace(self.frame, regions=(replace(self.region, bbox=(1, 2, 3, 4)),))))
        for other in altered:
            with self.assertRaises(ValueError):
                manager.reload(self.path, approved=replace(self.approved, selection=other),
                               key=KEY, package_sha256=pin)
        with patch.object(manager.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            manager.save(self.path, packet, approved=self.approved, key=KEY)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), packet)
        with self.assertRaises(ValueError):
            manager.reload(self.path, approved=self.approved, key=KEY, package_sha256=digest("other"))
        bad = packet[:-1] + bytes([packet[-1] ^ 1])
        self.path.write_bytes(bad)
        with self.assertRaises(ValueError):
            manager.reload(self.path, approved=self.approved, key=KEY, package_sha256=sha256(bad).hexdigest())

    def test_even_authenticated_unexpected_payload_refused(self):
        header = self.selection.header()
        payload = self.produce()[len(header) + 4:-32]
        jpeg = manager._jpeg(payload, self.frame)
        hidden = jpeg[:-2] + b"hidden-before-EOI" + jpeg[-2:]
        with Image.open(BytesIO(hidden)) as permissive:
            permissive.load()
        pixels = zlib.decompress(payload[1:])
        comment = b"\xff\xfe\x00\x08secret"
        for raw in (self.raw, hidden, jpeg[:2] + comment + jpeg[2:], jpeg[:-2] + comment + jpeg[-2:],
                    payload + b"hidden", payload + zlib.compress(b""), payload[:-1],
                    b"\0" + zlib.compress(pixels + b"x"), b"\0" + zlib.compress(pixels[:-1]),
                    b"\0" + zlib.compress(hidden), b"\x03" + payload[1:],
                    jpeg + b"hidden", b"x" * (wire.MAX_JPEG + 1), b"", image(0, (320, 640)),
                    image(0, (321, 640), "JPEG")):
            packet = signed(header + len(raw).to_bytes(4, "big") + raw)
            with self.assertRaises(ValueError):
                manager.save(self.path, packet, approved=self.approved, key=KEY)
        packet = self.produce()
        with patch.object(wire, "MAX_TOTAL", 1):
            with self.assertRaises(ValueError):
                self.produce()
        with patch.object(wire, "MAX_TOTAL", len(payload) - 1):
            with self.assertRaises(ValueError):
                manager.save(self.path, packet, approved=self.approved, key=KEY)
        self.assertFalse(self.path.exists())

    def test_batch_total_and_exact_coverage(self):
        other = image(4)
        facts = data.image_identity(other)
        entry = Original("2" * 32, facts["image_sha256"], len(other), "png", 80, 60)
        entries = self.entries + (entry,)
        auth = authorization(entries, digest("seal"))
        frames = (self.frame, wire.Frame(entry.ref, digest("second"), **facts))
        selection = replace(self.selection, plan_sha256=auth["plan"].sha256, frames=frames)
        approved = manager.Approval(selection, (self.name, "second"),
                                    frozenset(e.image_sha256 for e in entries))
        sources = {self.frame.ref: self.raw, entry.ref: other}
        options = dict(**auth, entries=entries, open_original=lambda ref: BytesIO(sources[ref]))
        packet = self.produce(selection, **options)
        offset = len(selection.header())
        first_end = offset + 4 + int.from_bytes(packet[offset:offset + 4], "big")
        for body in (packet[:first_end], packet[:-32] + packet[offset:first_end]):
            with self.assertRaises(ValueError):
                manager.save(self.path, signed(body), approved=approved, key=KEY)
        total = len(packet) - offset - 8 - 32
        projected = sum(len(raw) for raw in manager._verify(packet, approved, KEY)["previews"].values())
        with patch.object(wire, "MAX_TOTAL", max(total, projected)):
            manager.save(self.path, packet, approved=approved, key=KEY)
        with patch.object(wire, "MAX_TOTAL", projected - 1):
            with self.assertRaises(ValueError):
                manager.save(self.path, packet, approved=approved, key=KEY)
        with patch.object(wire, "MAX_TOTAL", total - 1):
            with self.assertRaises(ValueError):
                manager.reload(self.path, approved=approved, key=KEY,
                               package_sha256=sha256(packet).hexdigest())
