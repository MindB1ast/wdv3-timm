import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from audit import cohort_stripes as stripes
from manager.optimizer_data import image_identity


class StripeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = self.enterContext(Image.new("RGBA", (39, 27)))
        for x in range(39):
            for y in range(27):
                self.image.putpixel((x, y), (x*5, y*7, (x ^ y)*3, (x*y) % 256))

    def compare(self, path):
        raw = path.read_bytes()
        args = path, hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest()
        self.assertEqual(stripes.identity(*args, stripe_rows=5), image_identity(raw))

    def test_exif_and_progressive(self):
        for mode in range(1, 9):
            exif = Image.Exif()
            exif[274] = mode
            for progressive in (False, True):
                with self.subTest(mode=mode, progressive=progressive):
                    path = self.root / "sample.jpg"
                    self.image.convert("RGB").save(path, exif=exif, progressive=progressive)
                    self.compare(path)

    def test_alpha_and_webp(self):
        for ext in ("png", "webp"):
            for mode in range(1, 9):
                path = self.root / ("sample." + ext)
                exif = Image.Exif()
                exif[274] = mode
                self.image.save(path, exif=exif)
                self.compare(path)

    def test_width_limit_after_orientation(self):
        for size, orientation in [((65537, 1), 1), ((1, 65537), 6)]:
            with Image.new("L", size) as image:
                image.getexif()[274] = orientation
                with self.assertRaisesRegex(ValueError, "stripe geometry"):
                    stripes.stripe_digest(image, 64, stripes.guard)

    def test_png_end_and_crc(self):
        out = io.BytesIO()
        self.image.save(out, "PNG")
        raw = out.getvalue()
        stripes.verify_png(io.BytesIO(raw))
        for broken in (raw[:-12], raw[:-1], raw[:-4]+bytes(4), raw+b"x",
                       raw[:-12]+b"\0\0\0\1"+raw[-8:], raw[:29]+bytes(4)+raw[33:]):
            with self.assertRaises(ValueError):
                stripes.verify_png(io.BytesIO(broken))

    def test_invalid_inputs(self):
        path = self.root / "sample.png"
        self.image.save(path)
        with self.assertRaises(ValueError):
            stripes.identity(path, "0"*32, "0"*64)
        raw = path.read_bytes()[:-30]
        path.write_bytes(raw)
        with self.assertRaises((ValueError, SyntaxError, OSError)):
            self.compare(path)
        self.image.save(path, save_all=True, append_images=[Image.new("RGBA", self.image.size)])
        with self.assertRaisesRegex(ValueError, "not static"):
            self.compare(path)

    def test_memory_guard_before_decode(self):
        path = self.root / "sample.jpg"
        self.image.convert("RGB").save(path, progressive=True)
        with patch.object(stripes.psutil, "virtual_memory") as memory:
            memory.return_value.available = stripes.RESERVE + 5*stripes.MIB
            with self.assertRaises(stripes.InsufficientMemory):
                self.compare(path)
