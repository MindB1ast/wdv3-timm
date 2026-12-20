"""Offline contract checks, including real disposable SQLite journal pairs."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import pod_tenant_smoke_plan as smoke
from . import pod_standalone_models as models
from .remote_rental import Blocked


def inventory():
    prefix = f"wd/{models.CA}/"
    files = {prefix + name: dict(sha256=pin, bytes=100) for name, pin in models.CA_PINS.items()}
    files[prefix + "model.safetensors"] = dict(sha256="a"*64, bytes=400 << 20)
    files[prefix + "selected_tags.csv"] = dict(sha256="b"*64, bytes=12345)
    files[prefix + models.CACHE] = dict(sha256="e"*64, bytes=41)
    ca = dict(weights="model.safetensors", weights_sha256="a"*64, labels_sha256="b"*64,
              revision="c"*40)
    return dict(taggers={models.CA: ca}, files=files)


class SmokePlanTests(unittest.TestCase):
    def setUp(self):
        self.profile, self.size = smoke._profile(inventory())
        self.specs = tuple(smoke._pair(self.profile, "d"*64))

    def test_exact_pair_and_application_limits(self):
        self.assertEqual(self.profile["full"]["gen_threshold"], .15)
        self.assertEqual(self.profile["detectors"], [])
        self.assertEqual(self.profile["tagger"]["preprocess"], {"revision": "c"*40})
        self.assertEqual(self.size.resident, (400 << 20) + 12345 + 300)
        self.assertEqual(self.size.snapshot, self.size.resident + 41)
        for spec in self.specs:
            p = spec.plan
            self.assertEqual((p.role, p.partition, p.versions_sha256, p.vocabulary_sha256),
                             ("tag", "ordinary", "d"*64, "b"*64))
        large, small = (spec.entries[0] for spec in self.specs)
        self.assertEqual((large.pixels, small.pixels), (50_000_000, 1_000_000))
        self.assertNotEqual(large.image_sha256, small.image_sha256)
        with patch.object(smoke.journals, "verify", wraps=smoke.journals.verify) as verify:
            report = smoke._rehearse(self.specs, 12000, self.size)
        verify.assert_called_once()
        self.assertFalse(verify.call_args.args[0].exists())
        self.assertEqual(report["journals_verified"], 2)
        self.assertEqual(report["resident_max_bytes"], self.size.resident)
        self.assertEqual(report["snapshot_bytes"], self.size.snapshot)
        self.assertTrue(report["projected_setup_end_s"] < report["first_until_s"] < report["work_end_s"]
                        < report["last_until_s"] < report["stop_reserve_start_s"])
        self.assertEqual((report["idle_s"], report["max_polls_per_slot"]), (15, 12))
        self.assertEqual((report["export_cap_s"], report["first_window_s"]), (180, 150))
        self.assertTrue(report["forecast_only"])
        for field in ("runtime_verified", "deadlines_guaranteed", "transition_verified",
                      "close_verified", "full_export_fits_first_window"):
            self.assertFalse(report[field], field)
        self.assertEqual(report["setup_upload_bound_bytes"], 3_836_323_634)
        self.assertEqual(report["upload_bytes"], 4_572_962_048 - (64 << 20) + large.size + small.size)
        self.assertEqual(report["download_bytes"], 96_223_319)
        self.assertEqual(report["download_limit_bytes"], 100_000_000)
        self.assertEqual(report["download_margin_bytes"], 3_776_681)
        self.assertTrue(0 < report["sealed_request_bound_bytes"] <= 4096)
        self.assertFalse(report["authorized"])
        self.assertFalse(report["tcp_ack_and_billing_verified"])
        self.assertTrue(all(type(value) in (bool, int) for value in report.values()))

    def test_refuse_pin_drift(self):
        for name in (*models.CA_PINS, "model.safetensors", "selected_tags.csv"):
            data = inventory()
            data["files"][f"wd/{models.CA}/{name}"]["sha256"] = "0"*64
            with self.subTest(name=name), self.assertRaises(ValueError):
                smoke._profile(data)

    def test_small_estimate_alone_does_not_admit_full_frame(self):
        entries = [spec.entries[0] for spec in self.specs]
        with self.assertRaises(MemoryError):
            smoke._resources(entries, 12000, self.size, 4 << 30, 10**10)
        with self.assertRaises(ValueError):
            smoke._resources(entries, 12000, self.size, 16 << 30, self.size.snapshot)

    def test_exact_ram_and_resident_boundaries(self):
        entries = [spec.entries[0] for spec in self.specs]
        minimum = smoke.admission(entries[0], (), 12000, smoke.WORKSPACE).ram + smoke.RESERVE
        with self.assertRaises(MemoryError):
            smoke._resources(entries, 12000, self.size, minimum - 1, 10**10)
        with self.assertRaises(ValueError):
            self.size.check_limit(self.size.resident - 1)
        for extra in (0, 1):
            report = smoke._resources(entries, 12000, self.size, minimum + extra, 10**10)
            self.assertEqual(report["admission_ram_with_reserve_bytes"], minimum)
            self.size.check_limit(self.size.resident + extra)

    def test_revision_cache_only_changes_snapshot_and_disk(self):
        data = inventory()
        del data["files"][f"wd/{models.CA}/{models.CACHE}"]
        data["taggers"][models.CA]["revision"] = None
        _, sizes = smoke._profile(data)
        self.assertEqual(sizes.resident, self.size.resident)
        self.assertEqual(sizes.snapshot, self.size.snapshot - 41)
        entries = [spec.entries[0] for spec in self.specs]
        disk = smoke._resources(entries, 12000, sizes, 16 << 30, 10**10)["disk_floor_bytes"]
        with self.assertRaises(ValueError):
            smoke._resources(entries, 12000, self.size, 16 << 30, disk)

    def test_lf_checkout_refuses_real_source_drift(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        checkout = root / "checkout"
        sources = {}
        self.assertEqual({module.__name__ for module in smoke.LOGIC}, {
            "wdv3_server.inference_core", "wdv3_server.manifest", "wdv3_server.cuda_service",
            "wdv3_server.inference", "Scripts.optimizer_executor", "wdv3_server.resident_models",
            "wdv3_server.standalone"})
        for module in smoke.LOGIC:
            name = module.__name__.replace(".", "/") + ".py"
            raw = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
            staged, local = root / "app" / name, checkout / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            local.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(raw)
            local.write_bytes(raw.replace(b"\n", b"\r\n"))
            sources[name] = dict(sha256=sha256(raw).hexdigest())
            self.enterContext(patch.object(module, "__file__", str(local)))
        self.enterContext(patch.object(smoke.version, "CHECKOUT", checkout))
        raw = json.dumps(dict(sources=sources)).encode()
        (root / smoke.version.bundle.MANIFEST).write_bytes(raw)
        pin = sha256(raw).hexdigest()
        smoke._check_checkout(root, pin)
        for name in sources:
            for path in (checkout / name, root / "app" / name):
                original = path.read_bytes()
                path.write_bytes(original + b"# real drift\n")
                with self.subTest(path=path), self.assertRaises(smoke.version.CheckoutDrift):
                    smoke._check_checkout(root, pin)
                path.write_bytes(original)

    def test_archive_growth_refused(self):
        with patch.object(smoke, "ARCHIVE", 16 << 20), self.assertRaises(Blocked):
            smoke._rehearse(self.specs, 12000, self.size)

    def test_cli_mandatory_mode_and_redaction(self):
        args = ["--standalone", "private-code", "--models", "private-models",
                "--standalone-sha256", "0"*64, "--models-sha256", "1"*64]
        for prefix in ([], ["--check"], ["--check-only"]):
            out = StringIO()
            with self.subTest(prefix=prefix), redirect_stdout(out), redirect_stderr(out):
                self.assertEqual(smoke.main(prefix + args), 1)
            report = json.loads(out.getvalue())
            self.assertFalse(report["ok"])
            self.assertFalse(report["authorized"])
            self.assertNotIn("private", out.getvalue())

    def test_checkout_incompatibility_is_not_a_fallback(self):
        code, weights = smoke.version.R3
        out = StringIO()
        with patch.object(smoke.version, "expected_versions",
                          side_effect=smoke.version.CheckoutDrift("private")) as expected, redirect_stdout(out):
            self.assertEqual(smoke.main(["--check-only", "--standalone", "code", "--models", "models",
                                         "--standalone-sha256", code, "--models-sha256", weights]), 1)
        expected.assert_called_once_with("code", "models", standalone_sha256=code,
                                         models_sha256=weights, ram=1 << 30, vram=2 << 30)
        self.assertEqual(json.loads(out.getvalue())["reason"], "checkout_drift")
        self.assertNotIn("private", out.getvalue())
