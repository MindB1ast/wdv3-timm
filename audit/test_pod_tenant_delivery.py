"""Local byte fixtures only. No transport, installer execution or model loading."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audit import pod_standalone_bundle as code, pod_standalone_models as models
from audit import pod_tenant_check_bundle as checker, pod_tenant_delivery as delivery
from audit import pod_tenant_install as installer


class ShortStream(io.BytesIO):
    def read(self, n=-1):
        if not 0 < n <= 65536:
            raise AssertionError("unbounded read")
        return super().read(min(n, 1337))

    def write(self, data):
        if len(data) > 65536:
            raise AssertionError("unbounded write")
        return super().write(data[:777])


@unittest.skipUnless(os.environ.get("WDV3_REAL_DELIVERY") == "1", "opt-in local release")
class ReleasePlanTests(unittest.TestCase):
    def test_external_release_pins(self):
        # Same local inputs as the plan CLI; no output tree or stream.
        env = os.environ
        report = delivery.plan(env["CODE_DIR"], env["MODELS_DIR"], env["CHECK_STAGE"],
                               standalone_sha256=env["CODE"], models_sha256=env["MODELS"],
                               check_sha256=env["CHECK"], deadline=time.monotonic() + 3600)
        self.assertEqual(report["manifest_sha256"], env["WDV3_DELIVERY_SHA256"])
        self.assertLessEqual(report["wire_bytes"], 4_500_000_000)


class DeliveryFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.addCleanup(self.unlock)
        bundle, model, stage = self.inputs = tuple(self.base / n for n in ("code", "model", "stage"))
        self.dest = self.base / "slot"
        wheel = b"x" * (2 * delivery.BLOCK + 13)
        wheels = {"fixture": dict(file="fixture-1-py3-none-any.whl", version="1",
                                  sha256=sha256(wheel).hexdigest())}
        requirements = b"fixture==1 --hash=sha256:" + sha256(wheel).hexdigest().encode() + b"\n"
        self.enterContext(patch.object(code, "_policy", return_value=(wheels, requirements)))
        self.enterContext(patch.object(code, "SOURCES", (code.ENTRY,)))
        app = bundle / "app" / code.ENTRY
        app.parent.mkdir(parents=True)
        source = b"raise AssertionError('must never execute')\n"
        app.write_bytes(source)
        (bundle / "wheels").mkdir()
        self.wheel = bundle / "wheels" / wheels["fixture"]["file"]
        self.wheel.write_bytes(wheel)
        (bundle / code.REQUIREMENTS).write_bytes(requirements)
        manifest = code._manifest({code.ENTRY: dict(bytes=len(source), sha256=sha256(source).hexdigest())},
                                  wheels, requirements)
        (bundle / code.MANIFEST).write_bytes(manifest)

        vit = model / "wd/vit"
        vit.mkdir(parents=True)
        (model / "yolo").mkdir()
        (vit / "config.json").write_text(json.dumps(dict(
            architecture="vit_fixture", pretrained_cfg=dict(input_size=[3, 224, 224],
                                                             mean=[], std=[], interpolation="nearest"))))
        (vit / "selected_tags.csv").write_bytes(b"fixture")
        (vit / "model.safetensors").write_bytes(b"weights")
        rev = vit / models.CACHE
        rev.parent.mkdir(parents=True)
        rev.write_bytes(b"a" * 40 + b"\n")
        (model / models.MANIFEST).touch()
        metadata = models._encode(models._inventory(model, installed=True))
        (model / models.MANIFEST).write_bytes(metadata)
        self.pins = dict(standalone_sha256=sha256(manifest).hexdigest(),
                         models_sha256=sha256(metadata).hexdigest(),
                         check_sha256=checker.build(stage))
        self.args = dict(self.pins, deadline=time.monotonic() + 60)
        self.plan = delivery.plan(*self.inputs, **self.args)
        self.approved = dict(self.args, expected_manifest_sha256=self.plan["manifest_sha256"])

    def unlock(self):
        for folder, _, _ in os.walk(self.base):
            Path(folder).chmod(0o700)

    def wire(self):
        output = ShortStream()
        self.assertEqual(delivery.write(output, *self.inputs, **self.approved), self.plan)
        return output.getvalue()


@unittest.skipUnless(sys.platform == "linux" and os.environ.get("WDV3_PRIVATE_DELIVERY_PARENT"),
                     "opt-in nonroot Linux private parent")
class LinuxHostTests(DeliveryFixture):
    def test_receive_and_installer_space_after_claim(self):
        parent = installer._root(os.environ["WDV3_PRIVATE_DELIVERY_PARENT"])
        installer._private(parent)
        work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=parent, prefix="delivery-")))
        dest = work / "slot"
        try:
            report = delivery.receive(ShortStream(self.wire()), dest, **self.approved)
            self.assertEqual(report, self.plan)
            root, check = dest / "root", dest / "check"
            installer._private(root)
            installer._private(check)
            self.assertEqual(installer._check_pin(check), self.pins["check_sha256"])
            installer._exact(root, ("standalone", "models"))
            (root / ".install").mkdir(mode=0o700)
            installer._space(root, 16 << 30)
        finally:
            for folder, _, _ in os.walk(work):
                Path(folder).chmod(0o700)


class DeliveryTests(DeliveryFixture):
    def setUp(self):
        super().setUp()
        if sys.platform == "linux":
            self.fs = self.enterContext(patch.object(os, "statvfs", return_value=SimpleNamespace(
                f_bsize=4096, f_frsize=4096, f_bavail=1 << 24, f_favail=10000)))

    def receive(self, data, **changes):
        with patch.object(delivery, "_host"):
            return delivery.receive(ShortStream(data), self.dest, **(self.approved | changes))

    def test_plan_cli_and_wire(self):
        args = ["plan"]
        for key, path in zip(("standalone", "models", "check"), self.inputs):
            args.extend(["--" + key, str(path), "--" + key + "-sha256", self.pins[key + "_sha256"]])
        output = io.StringIO()
        with redirect_stdout(output):
            delivery.main(args)
        self.assertEqual(json.loads(output.getvalue()), self.plan)
        data = self.wire()
        self.assertEqual(len(data), self.plan["wire_bytes"])
        self.assertNotIn(str(self.base).encode(), data)
        self.assertNotIn((self.inputs[2] / "check.sha256").read_bytes(), data)
        self.assertEqual(set(self.base.iterdir()), set(self.inputs))
        with patch.object(delivery, "LIMIT", len(data) - 1):
            with self.assertRaises(ValueError):
                delivery.plan(*self.inputs, **self.args)

    def test_preflight_refusal_emits_nothing(self):
        for key in (*self.pins, "expected_manifest_sha256"):
            for value in ("A" * 64, "0" * 64, "", "a" * 64 + "\n"):
                with self.subTest(key=key, value=value):
                    out = ShortStream()
                    with self.assertRaises(ValueError):
                        delivery.write(out, *self.inputs, **(self.approved | {key: value}))
                    self.assertFalse(out.getvalue())
        with self.assertRaises(TimeoutError):
            delivery.plan(*self.inputs, **(self.args | dict(deadline=0)))

    def test_extras_and_tampering(self):
        bundle, model, stage = self.inputs
        for folder in (bundle / "app", model / "yolo", stage, stage / "check/audit"):
            extra = folder / "operator-secret"
            extra.mkdir()
            with self.assertRaises(ValueError):
                delivery.plan(*self.inputs, **self.args)
            extra.rmdir()
        for path in (self.wheel, bundle / "app" / code.ENTRY, bundle / code.MANIFEST,
                     model / "wd/vit/model.safetensors", model / models.MANIFEST,
                     stage / "check.sha256", stage / "check/audit/pod_tenant_install.py"):
            original = path.read_bytes()
            path.write_bytes(b"!" + original[1:])
            out = ShortStream()
            with self.assertRaises(ValueError):
                delivery.write(out, *self.inputs, **self.approved)
            self.assertFalse(out.getvalue())
            path.write_bytes(original)

    def test_yolo_second_pass_with_and_without_detectors(self):
        model = self.inputs[1]
        folder = model / "yolo"
        original = delivery._source
        extra = folder / "unexpected.pt"

        def inject(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path.name == "check.sha256":
                extra.touch()
            return result

        for populated in (False, True):
            if populated:
                for name in models.YOLO.values():
                    (folder / name).write_bytes(b"fixture")
            raw = models._encode(models._inventory(model, installed=True))
            (model / models.MANIFEST).write_bytes(raw)
            args = self.args | dict(models_sha256=sha256(raw).hexdigest())
            delivery.plan(*self.inputs, **args)
            with patch.object(delivery, "_source", side_effect=inject), self.assertRaises(ValueError):
                delivery.plan(*self.inputs, **args)
            self.assertTrue(extra.exists())
            extra.unlink()

    def test_hardlink_and_symlink(self):
        outside = self.base / "outside"
        os.link(self.wheel, outside)
        with self.assertRaises(ValueError):
            delivery.plan(*self.inputs, **self.args)
        self.wheel.unlink()
        try:
            self.wheel.symlink_to(outside)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaises(ValueError):
            delivery.plan(*self.inputs, **self.args)

    def test_host_gate(self):
        with patch.object(sys, "platform", "linux"), patch.object(os, "getuid", return_value=0,
                                                                 create=True):
            with self.assertRaises(ValueError):
                delivery._host(Path("/srv/slot"))
        for path in ("relative", "/srv/../slot", "/srv//slot", "/srv/slot/"):
            with self.assertRaises(ValueError):
                delivery.receive(ShortStream(), path, **self.approved)

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_roundtrip_install_layout_and_replay(self):
        data = self.wire()
        self.assertEqual(self.receive(data), self.plan)
        root, check = self.dest / "root", self.dest / "check"
        installer._exact(self.dest, ("root", "check"))
        installer._exact(root, ("standalone", "models"))
        for folder in (self.dest, root, check, check / "audit"):
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        with patch.object(installer, "_private"):
            self.assertEqual(installer._check_pin(check), self.pins["check_sha256"])
        for path in (check / "audit").iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        for folder in root.iterdir():
            installer._readonly(folder)
            for path in (folder, *folder.rglob("*")):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o500 if path.is_dir() else 0o400)
        models.verify(root / "models", expected_manifest_sha256=self.pins["models_sha256"])
        self.assertEqual((root / "standalone/wheels" / self.wheel.name).read_bytes(),
                         self.wheel.read_bytes())
        with self.assertRaises(FileExistsError):
            self.receive(data)

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_manifest_before_mkdir(self):
        data = self.wire()
        length = int.from_bytes(data[:4], "big")
        for invalid in (b"", data[:12], b"\xff" * 4, data[:4] + b"!" + data[5:]):
            with self.assertRaises(ValueError):
                self.receive(invalid)
            self.assertFalse(self.dest.exists())
        for key in self.approved.keys() - {"deadline"}:
            with self.assertRaises(ValueError):
                self.receive(data, **{key: "0" * 64})
            self.assertFalse(self.dest.exists())
        for bad in ("../escape", "/tmp/file", "root/models/../key", "check/audit/extra.py",
                    "root/standalone/app/../../x.py", "root/models/secret", "root\\models\\x"):
            meta = json.loads(data[4:4 + length])
            meta["files"][bad] = [1, "1" * 64]
            raw = delivery._encode(meta)
            with self.assertRaises(ValueError):
                self.receive(len(raw).to_bytes(4, "big") + raw,
                             expected_manifest_sha256=sha256(raw).hexdigest())
            self.assertFalse(self.dest.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_space_before_mkdir_and_after_copy(self):
        data = self.wire()
        length = int.from_bytes(data[:4], "big")
        files = json.loads(data[4:4 + length])["files"]
        dirs = {Path("root/models/yolo")}
        for name in files:
            dirs.update(Path(name).parents)
        after_bytes = (16 << 30) + 2 * 4096
        after_inodes = 1024 + 1
        inode_floor = after_inodes + len(files) + len(dirs)
        blocks = sum((entry[0] + 4095) // 4096 for entry in files.values())
        required = after_bytes + (blocks + len(files) + 2 * len(dirs)) * 4096

        def space(size, count):
            return SimpleNamespace(f_bsize=4096, f_frsize=512, f_bavail=size // 512, f_favail=count)

        for short in (space(required - 512, inode_floor), space(required, inode_floor - 1)):
            self.fs.return_value = short
            with self.assertRaises(ValueError):
                self.receive(data)
            self.assertFalse(self.dest.exists())
        for i, after in enumerate((space(after_bytes - 512, after_inodes),
                                   space(after_bytes, after_inodes - 1))):
            self.dest = self.base / f"low{i}"
            self.fs.side_effect = [space(required, inode_floor), after]
            with self.assertRaises(ValueError):
                self.receive(data)
            self.assertTrue(self.dest.is_dir())
        self.dest = self.base / "exact"
        self.fs.side_effect = [space(required, inode_floor), space(after_bytes, after_inodes)]
        self.assertEqual(self.receive(data), self.plan)

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_blocked_alarm_refused_without_changing_mask_or_handler(self):
        previous = signal.getsignal(signal.SIGALRM)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            with patch.object(delivery, "_host") as host, self.assertRaises(ValueError):
                delivery.receive(ShortStream(), self.dest, **self.approved)
            host.assert_not_called()
            self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), mask | {signal.SIGALRM})
            self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_busy_timer_not_replaced(self):
        with patch.object(signal, "getitimer", return_value=(5, 2)), \
                patch.object(signal, "setitimer") as timer, patch.object(signal, "signal") as handler:
            with self.assertRaises(ValueError):
                delivery.receive(ShortStream(), self.dest, **self.approved)
            timer.assert_not_called()
            handler.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_host_under_deadline_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGALRM)
        with patch.object(delivery, "_host", side_effect=lambda _: time.sleep(1)) as host:
            with self.assertRaises(TimeoutError):
                delivery.receive(ShortStream(), self.dest,
                                 **(self.approved | dict(deadline=time.monotonic() + 0.1)))
            host.assert_called_once_with(self.dest)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))
        self.assertFalse(self.dest.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_deadline_interrupts_blocked_header_and_restores_alarm(self):
        previous = signal.getsignal(signal.SIGALRM)
        reader, writer = os.pipe()
        with os.fdopen(writer, "wb"), os.fdopen(reader, "rb", 0) as stream:
            with patch.object(delivery, "_host"), self.assertRaises(TimeoutError):
                delivery.receive(stream, self.dest,
                                 **(self.approved | dict(deadline=time.monotonic() + 0.1)))
        self.assertFalse(self.dest.exists())
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_unlisted_file_at_eof_blocks_handoff(self):
        extra = self.dest / "root/models/yolo/extra"

        class Inject(ShortStream):
            def read(self, n=-1):
                data = super().read(n)
                if not data:
                    extra.touch()
                return data

        stream = Inject(self.wire())
        with patch.object(delivery, "_host"), self.assertRaises(ValueError):
            delivery.receive(stream, self.dest, **self.approved)
        self.assertTrue(extra.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux receiver")
    def test_damaged_payload_and_permanent_claim(self):
        data = self.wire()
        for i, bad in enumerate((data[:-1], data + b"x", data[:-1] + bytes([data[-1] ^ 1]))):
            self.dest = self.base / f"slot{i}"
            with self.assertRaises(ValueError):
                self.receive(bad)
            with self.assertRaises(FileExistsError):
                self.receive(data)
        self.dest = self.base / "alias"
        self.dest.symlink_to(self.base, target_is_directory=True)
        with self.assertRaises(FileExistsError):
            self.receive(data)
        self.assertFalse((self.base / "root").exists())
