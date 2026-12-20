import hashlib
import io
import json
import secrets
import sqlite3
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

from .contract import PROTOCOL, Cancelled, Plan, digest
from .delivery import CHUNK, fingerprint, receive
from .manifest import LIMITS, MIB, RESERVE, Memory, Original, estimate, schedule
from .prepare import (_MAX_JPEG_METADATA, _MAX_JPEG_SEGMENTS, _baseline_cost, _preflight,
                      identity, prepare_adapter)
from .receipts import Challenge, Preparation, consume, mac, verify


def original(index, width, height, size=1, ext="jpg"):
    return Original(f"{index:032x}", digest(index), size, ext, width, height)


def spec_for(entries):
    challenge = Challenge(secrets.token_hex(16), digest("node"), digest("code"), digest("versions"),
                          digest("isolation"), digest("environment"))
    plan = Plan(PROTOCOL, secrets.token_hex(16), 1, "prepare", "unassigned", None,
                tuple(e.commitment for e in entries), schedule(entries), digest("none"),
                LIMITS, challenge.commitment, digest("none"))
    return Preparation(plan, entries, challenge)


class PlanningTest(unittest.TestCase):
    def test_exact_limits_and_tail(self):
        first = original(1, 10000, 5000, 32 * MIB)
        second = original(2, 6000, 5000)
        third = original(3, 1, 1)
        self.assertEqual(schedule((first, second, third)), (2, 3))
        self.assertEqual(schedule((first, replace(second, width=6001), third)), (1, 3))
        for ext in ("png", "webp"):
            small = original(4, 4000, 4000, ext=ext)
            with self.assertRaises(ValueError):
                replace(small, height=4001)
        for changes in (dict(size=32 * MIB + 1), dict(height=5001), dict(ext="gif"), dict(width=True)):
            with self.assertRaises(ValueError):
                replace(first, **changes)
        self.assertEqual(schedule(tuple(original(i, 2, 1, 32 * MIB) for i in range(5))), (4, 5))
        entries = tuple(original(i, 2, 1) for i in range(35))
        spec = spec_for(entries)
        self.assertEqual(spec.plan.ends, (16, 32, 35))
        for changes in (dict(ends=(15, 31, 35)), dict(inputs=spec.plan.inputs[::-1]),
                        dict(limits_sha256=digest("other")), dict(ends=(16, 32))):
            with self.assertRaises(ValueError):
                replace(spec, plan=replace(spec.plan, **changes))
        with self.assertRaises(ValueError):
            replace(spec, entries=entries[::-1])

    def test_resource_admission(self):
        entry = original(1, 500, 500)
        base = estimate(entry)
        self.assertGreater(estimate(entry, progressive=True).ram, base.ram)
        self.assertGreater(estimate(replace(entry, width=25000, height=10)).ram, base.ram)
        one = estimate(entry, crops=[(400, 400)])
        both = estimate(entry, crops=[(400, 400)] * 2, workspace=Memory(128, 256))
        self.assertGreater(both.ram, one.ram)
        self.assertGreater(both.vram, one.vram)
        Memory(RESERVE + both.ram, both.vram).admit(both)
        for free in (Memory(RESERVE + both.ram - 1, both.vram), Memory(RESERVE + both.ram, both.vram - 1)):
            with self.assertRaises(MemoryError):
                free.admit(both)


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        self.raw = b"x" * (CHUNK + 3)
        sha, size = fingerprint(io.BytesIO(self.raw))
        self.entry = Original("a" * 32, sha, size, "png", 2, 3)

    def test_upload_and_rejection(self):
        with receive(self.entry, io.BytesIO(self.raw)) as stream:
            self.assertEqual(stream.read(), self.raw)
        self.assertTrue(stream.closed)
        for raw in (self.raw[:-1], self.raw + b"x", self.raw[:-1] + b"y"):
            with self.assertRaises(ValueError), receive(self.entry, io.BytesIO(raw)):
                self.fail()
        with self.assertRaises(ValueError):
            replace(self.entry, cdn_md5="https://cdn.donmai.us/a?secret")

    def test_cdn(self):
        md5 = hashlib.md5(self.raw, usedforsecurity=False).hexdigest()
        entry = replace(self.entry, cdn_md5=md5)
        with patch("wdv3_server.delivery.http.client.HTTPSConnection") as tls:
            conn = tls.return_value
            response = conn.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.getheader.side_effect = lambda name, default=None: default
            response.read.side_effect = io.BytesIO(self.raw).read
            with self.assertRaises(ValueError), receive(entry):
                self.fail()
            with receive(entry, cdn_pin=entry.commitment) as stream:
                self.assertEqual(stream.read(), self.raw)
            tls.assert_called_once_with("cdn.donmai.us", timeout=20)
            conn.request.assert_called_once_with("GET", f"/original/{md5[:2]}/{md5[2:4]}/{md5}.png",
                                                 headers={"Accept-Encoding": "identity"})
            self.assertLessEqual(max(c.args[0] for c in response.read.call_args_list), CHUNK)
            with patch("wdv3_server.delivery.time.monotonic", side_effect=[0, 61]), \
                    self.assertRaises(ValueError), receive(entry, cdn_pin=entry.commitment):
                self.fail()
            for bad in (replace(entry, cdn_md5="f" * 32), replace(entry, image_sha256="a" * 64)):
                response.read.side_effect = io.BytesIO(self.raw).read
                with self.assertRaises(ValueError), receive(bad, cdn_pin=bad.commitment):
                    self.fail()
            for status in (301, 302, 307, 308, 401):
                response.status = status
                with self.assertRaises(ValueError), receive(entry, cdn_pin=entry.commitment):
                    self.fail()
            response.status = 200
            response.getheader.side_effect = {"Content-Length": "999999999"}.get
            with self.assertRaises(ValueError), receive(entry, cdn_pin=entry.commitment):
                self.fail()
            conn.request.side_effect = OSError("Bearer private /home/local/caption.txt")
            with self.assertNoLogs(), self.assertRaises(ValueError) as err, receive(entry, cdn_pin=entry.commitment):
                self.fail()
            self.assertEqual(str(err.exception), "original delivery rejected")
            self.assertEqual(set(asdict(entry)), {"ref", "image_sha256", "size", "ext", "width", "height", "cdn_md5"})


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_bytes(32)
        self.files = {}

    def image(self, fmt, orientation=1):
        from PIL import Image

        with Image.new("RGB", (9, 5), (10, 30, 70)) as image:
            image.paste((250, 230, 40), (0, 0, 3, 2))
            image.paste((40, 190, 90), (6, 3, 8, 5))
            exif = Image.Exif()
            exif[274] = orientation
            stream = io.BytesIO()
            image.save(stream, format=fmt, exif=exif, progressive=True)
            raw = stream.getvalue()
        with Image.open(io.BytesIO(raw)) as saved:
            self.assertEqual(saved.format, fmt)
            self.assertEqual(saved.getexif().get(274), orientation)
            if fmt == "JPEG":
                self.assertTrue(saved.info.get("progressive") or saved.info.get("progression"))
        ref = secrets.token_hex(16)
        self.files[ref] = raw
        return Original(ref, hashlib.sha256(raw).hexdigest(), len(raw), fmt.lower(), 9, 5)

    def adapter(self, spec, **options):
        params = dict(key=self.key, runtime=spec.challenge, available=lambda: Memory(2 << 30, 0),
                      upload=lambda ref: io.BytesIO(self.files[ref]))
        return prepare_adapter(spec, **(params | options))

    def baseline(self, mode="RGB", orientation=None):
        from PIL import Image

        with Image.new(mode, (1025, 517)) as image, io.BytesIO() as data:
            image.paste("white", (7, 250, 822, 516))
            exif = Image.Exif()
            if orientation is not None:
                exif[274] = orientation
            image.save(data, "JPEG", exif=exif if exif else b"")
            return self.register_jpeg(data.getvalue())

    def register_jpeg(self, raw):
        ref = secrets.token_hex(16)
        self.files[ref] = raw
        return Original(ref, hashlib.sha256(raw).hexdigest(), len(raw), "jpg", 1025, 517)

    def test_baseline_single_raster_and_bounded_conversions(self):
        from PIL import Image
        from manager.optimizer_data import image_identity

        convert = Image.Image.convert
        for mode, orientation in (("RGB", None), ("L", None), ("RGB", 1)):
            entry = self.baseline(mode, orientation)
            spec = spec_for((entry,))
            expected = image_identity(self.files[entry.ref])
            free = Memory(RESERVE + _baseline_cost(entry).ram, 0)
            with self.assertRaises(MemoryError):
                free.admit(estimate(entry))
            run, accept = self.adapter(spec, available=lambda: free)
            sizes = []

            def bounded(image, target, *args, **kwargs):
                self.assertEqual((image.mode, target), (mode, "RGBA"))
                self.assertLessEqual(4 * image.width * image.height, MIB)
                sizes.append(image.height)
                return convert(image, target, *args, **kwargs)

            with self.subTest(mode=mode, orientation=orientation), \
                    patch("PIL.ImageOps.exif_transpose", side_effect=AssertionError("full copy")), \
                    patch.object(Image.Image, "convert", bounded):
                frame, = accept(spec.plan, run(spec.plan, self.assertTrue, lambda: False))["frames"]
                self.assertEqual({k: frame[k] for k in expected}, expected)
                self.assertEqual(sum(sizes), entry.height)
                self.assertGreater(len(sizes), 1)
            with self.assertRaises(MemoryError):
                identity(io.BytesIO(self.files[entry.ref]), entry, lambda: free)

    def test_baseline_requires_proven_scan_and_orientation(self):
        from manager.optimizer_data import image_identity

        entry = self.baseline()
        raw = self.files[entry.ref]
        sof = raw.index(b"\xff\xc0")
        sos = raw.index(b"\xff\xda")
        cases = {
            "extended": raw[:sof + 1] + b"\xc1" + raw[sof + 2:],
            "partial": raw[:sos] + b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00" + raw[sos + 14:],
            "duplicate selector": raw[:sos + 7] + raw[sos + 5:sos + 6] + raw[sos + 8:],
            "extra scan": raw[:-2] + raw[sos:],
            "early EOI": raw + b"\xff\xd9",
            "unknown metadata": raw[:2] + b"\xff\xe1\x00\x06test" + raw[2:],
        }
        entries = {name: self.register_jpeg(data) for name, data in cases.items()}
        entries["CMYK"] = self.baseline("CMYK")
        for orientation in (2, 6):
            rotated = self.baseline(orientation=orientation)
            entries[str(orientation)] = rotated
            spec = spec_for((rotated,))
            frame, = self.adapter(spec)[0](spec.plan, self.assertTrue, lambda: False)["frames"]
            expected = image_identity(self.files[rotated.ref])
            self.assertEqual({k: frame[k] for k in expected}, expected)
        for name, candidate in entries.items():
            spec = spec_for((candidate,))
            free = Memory(RESERVE + _baseline_cost(candidate).ram, 0)
            with self.subTest(name=name), patch("PIL.Image.open", side_effect=AssertionError("opened")), \
                    self.assertRaises(MemoryError):
                self.adapter(spec, available=lambda: free)[0](spec.plan, self.fail, lambda: False)

    def test_jpeg_segment_limits_before_pillow_on_every_path(self):
        entries = (self.baseline(), self.baseline("CMYK"), self.baseline(orientation=6),
                   self.image("JPEG", 1))  # progressive
        floods = {
            "APP": (b"\xff\xef\x00\x02", _MAX_JPEG_METADATA + 1),
            "COM": (b"\xff\xfe\x00\x03x", _MAX_JPEG_METADATA + 1),
            "tables": (b"\xff\xdb\x00\x43\x00" + bytes([1]) * 64, _MAX_JPEG_SEGMENTS),
        }
        for entry in entries:
            raw = self.files[entry.ref]
            sos = raw.index(b"\xff\xda")
            for name, (segment, count) in floods.items():
                for cut in (0, count // 2, count):
                    data = raw[:2] + segment * cut + raw[2:sos] + segment * (count - cut) + raw[sos:]
                    bad = replace(entry, size=len(data), image_sha256=hashlib.sha256(data).hexdigest())
                    with self.subTest(entry=entry.ref, flood=name, cut=cut), \
                            patch("PIL.Image.open", side_effect=AssertionError("opened")), \
                            self.assertRaises(ValueError):
                        identity(io.BytesIO(data), bad, lambda: Memory(2 << 30, 0), prepare=True)

    def test_jpeg_segment_boundary_keeps_strip_path(self):
        from manager.optimizer_data import image_identity

        raw = self.files[self.baseline().ref]
        offset, count = 2, 1  # exclude SOI, include SOS
        while raw[offset:offset + 2] != b"\xff\xda":
            self.assertEqual(raw[offset], 255)
            offset += 2 + int.from_bytes(raw[offset + 2:offset + 4], "big")
            count += 1
        table = b"\xff\xdb\x00\x43\x00" + bytes([1]) * 64
        data = raw[:2] + table * (_MAX_JPEG_SEGMENTS - count) + raw[2:]
        entry = self.register_jpeg(data)
        free = Memory(RESERVE + _baseline_cost(entry).ram, 0)
        with patch("PIL.ImageOps.exif_transpose", side_effect=AssertionError("full copy")):
            frame = identity(io.BytesIO(data), entry, lambda: free, prepare=True)
        self.assertEqual(frame["pixel_sha256"], image_identity(data)["pixel_sha256"])
        extra = data[:2] + table + data[2:]
        bad = self.register_jpeg(extra)
        with patch("PIL.Image.open", side_effect=AssertionError("opened")), self.assertRaises(ValueError):
            identity(io.BytesIO(extra), bad, lambda: Memory(2 << 30, 0), prepare=True)

    def test_jpeg_metadata_at_limit_keeps_full_admission(self):
        from manager.optimizer_data import image_identity

        raw = self.files[self.baseline().ref]
        self.assertEqual(raw[2:4], b"\xff\xe0")  # encoder's JFIF counts too
        sos = raw.index(b"\xff\xda")
        comments = b"\xff\xfe\x00\x03x" * (_MAX_JPEG_METADATA - 1)
        data = raw[:sos] + comments + raw[sos:]
        entry = self.register_jpeg(data)
        full = estimate(entry).ram
        with patch("PIL.Image.open", side_effect=AssertionError("opened")), self.assertRaises(MemoryError):
            identity(io.BytesIO(data), entry, lambda: Memory(RESERVE + full - 1, 0), prepare=True)
        frame = identity(io.BytesIO(data), entry, lambda: Memory(RESERVE + full, 0), prepare=True)
        self.assertEqual(frame["pixel_sha256"], image_identity(data)["pixel_sha256"])

    def test_baseline_preflight_and_live_reserve(self):
        from PIL import Image

        entry = self.baseline()
        spec = spec_for((entry,))
        raw = self.files[entry.ref]
        sof = raw.index(b"\xff\xc0")
        for data in (raw[:-2], raw[:sof + 4] + b"\x0c" + raw[sof + 5:],
                     raw[:sof + 5] + b"\0\1" + raw[sof + 7:], raw[:sof + 19] + raw[sof:]):
            invalid = spec_for((self.register_jpeg(data),))
            with patch("PIL.Image.open", side_effect=AssertionError("opened")), self.assertRaises(ValueError):
                self.adapter(invalid)[0](invalid.plan, self.fail, lambda: False)
        with self.assertRaises(MemoryError):
            self.adapter(spec, upload=self.fail, available=lambda: Memory(
                RESERVE + _preflight(entry).ram - 1, 0))[0](spec.plan, self.fail, lambda: False)
        with patch("PIL.Image.open", side_effect=AssertionError("opened")), self.assertRaises(MemoryError):
            self.adapter(spec, available=lambda: Memory(
                RESERVE + _baseline_cost(entry).ram - 1, 0))[0](spec.plan, self.fail, lambda: False)
        crop = Image.Image.crop
        crops = []

        def first_strip(image, box):
            crops.append(box)
            return crop(image, box)

        def available():
            return Memory(RESERVE - 1 if crops else 2 << 30, 0)

        with patch.object(Image.Image, "crop", first_strip), self.assertRaises(MemoryError):
            self.adapter(spec, available=available)[0](spec.plan, self.fail, lambda: False)
        self.assertEqual(len(crops), 1)

    def test_manager_canon_and_replay(self):
        from manager.optimizer_data import image_identity

        cases = [("JPEG", n) for n in range(1, 9)] + [("PNG", 6), ("WEBP", 8)]
        entries = tuple(self.image(fmt, n) for fmt, n in cases)
        spec = spec_for(entries)
        run, accept = self.adapter(spec)
        counts = []
        receipt = accept(spec.plan, run(spec.plan, counts.append, lambda: False))
        self.assertEqual(counts, list(range(1, 11)))
        for frame, entry, (fmt, n) in zip(receipt["frames"], entries, cases, strict=True):
            with self.subTest(format=fmt, orientation=n):
                self.assertEqual((frame["width"], frame["height"]), (9, 5) if n <= 4 else (5, 9))
                expected = image_identity(self.files[entry.ref])
                self.assertEqual({k: frame[k] for k in expected}, expected)
        self.assertEqual(len({f["pixel_sha256"] for f in receipt["frames"][:8]}), 8)
        self.assertNotIn(self.key.hex(), json.dumps(receipt))
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("BEGIN")
        with patch("PIL.Image.open", side_effect=AssertionError("operator decoded pixels")):
            self.assertEqual(consume(db, spec, receipt, self.key), receipt["frames"])
        db.commit()
        db.execute("BEGIN")
        with self.assertRaises(ValueError):
            consume(db, spec, receipt, self.key)
        db.rollback()
        # Pixel identity is a signed executor fact: tamper without updating the MAC.
        for change in (dict(mac="f" * 64), dict(frames=receipt["frames"][::-1]),
                       dict(frames=receipt["frames"][:-1]), dict(simulated=True),
                       dict(frames=[dict(receipt["frames"][0], pixel_sha256="0" * 64), *receipt["frames"][1:]])):
            with self.assertRaises(ValueError):
                verify(spec, dict(receipt, **change), self.key)
        with self.assertRaises(ValueError):
            verify(spec, receipt, secrets.token_bytes(32))

    def test_receipt_pins_with_valid_mac(self):
        entry = self.image("JPEG", 6)
        spec = spec_for((entry,))
        run, accept = self.adapter(spec)
        receipt = accept(spec.plan, run(spec.plan, self.assertTrue, lambda: False))
        payload = {k: v for k, v in receipt.items() if k != "mac"}
        self.assertEqual(mac(self.key, payload), receipt["mac"])

        def reject_signed(changed):
            signed = dict(changed, mac=mac(self.key, changed))
            with self.assertRaises(ValueError):
                verify(spec, signed, self.key)

        for field in ("nonce", "node_sha256", "versions_sha256", "plan_sha256", "code_sha256",
                      "isolation_sha256", "environment_sha256"):
            with self.subTest(header=field):
                reject_signed({**payload, field: digest("other")[:len(payload[field])]})

        # The manifest permits either axis order, but no other dimensions.
        frame, = payload["frames"]
        for field, value in dict(ref="b" * 32, image_sha256=digest("other"), format="PNG",
                                 size=entry.size + 1, width=6, height=10).items():
            with self.subTest(frame=field):
                reject_signed(dict(payload, frames=[{**frame, field: value}]))

    def test_bad_png_crc_and_animation(self):
        from PIL import Image

        entry = self.image("PNG")
        raw = bytearray(self.files[entry.ref])
        raw[raw.index(b"IDAT") + 4] ^= 1
        animation = io.BytesIO()
        with Image.new("RGBA", (9, 5), "red") as a, Image.new("RGBA", (9, 5), "blue") as b:
            a.save(animation, format="PNG", save_all=True, append_images=[b])
        for data in (bytes(raw), animation.getvalue()):
            self.files[entry.ref] = data
            bad = replace(entry, image_sha256=hashlib.sha256(data).hexdigest(), size=len(data))
            spec = spec_for((bad,))
            with self.assertRaises((ValueError, SyntaxError, OSError)):
                self.adapter(spec)[0](spec.plan, self.fail, lambda: False)

    def test_reject_before_decode_and_no_simulation(self):
        entry = self.image("JPEG")
        spec = spec_for((entry,))
        with self.assertRaises(ValueError):
            self.adapter(spec, runtime=replace(spec.challenge, node_sha256="0" * 64))
        with self.assertRaises(ValueError):
            replace(spec, plan=replace(spec.plan, role="tag", partition="ordinary"))
        with self.assertRaises(ValueError):
            self.adapter(spec)[1](spec.plan, {"simulated": True, "count": 1})
        with self.assertRaises(Cancelled):
            self.adapter(spec)[0](spec.plan, self.fail, lambda: True)
        with patch("PIL.Image.open", side_effect=AssertionError("opened before preflight")) as decode:
            for bad in (replace(entry, ext="png"), replace(entry, height=9)):
                invalid = spec_for((bad,))
                with self.assertRaises((ValueError, OSError)):
                    self.adapter(invalid)[0](invalid.plan, self.fail, lambda: False)
            with self.assertRaises(MemoryError):
                self.adapter(spec, available=lambda: Memory(RESERVE + estimate(entry).ram, 0))[0](
                    spec.plan, self.fail, lambda: False)
            decode.assert_not_called()
