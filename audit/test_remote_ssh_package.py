import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from audit import remote_package
from audit.remote_ssh import deliver
from audit.test_remote_package import fixture


class DeliveryGate(unittest.IsolatedAsyncioTestCase):
    async def test_real_search_and_extra_model(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            job, _ = fixture(base, case=self)
            target = base/"bundle"
            pin = remote_package.build_package(target, pilot=job)["plan_sha256"]
            options = dict(job=job, approve=lambda _: True, host="127.0.0.1", port=1,
                           user="fixture", key=None, fingerprint="fixture", rental=Mock())
            options["rental"].destination.return_value = {"instance_id": "n", "generation": 1}
            verifier = remote_package.verify_before_delivery
            self.assertTrue(verifier(target, pin, job))
            with patch("audit.remote_package.verify_before_delivery", wraps=verifier) as check:
                options["job"] = dict(job, snapshot_sha256="0"*64)
                with self.assertRaises(ValueError):
                    await deliver(target, pin, **options)
                check.assert_called_once()
                options["job"] = job
                plan = json.loads((target/"plan.json").read_bytes())
                path = "models/unexpected"
                (target/path).write_bytes(b"fixture")
                plan["files"][path] = dict(bytes=7, sha256=hashlib.sha256(b"fixture").hexdigest())
                raw = remote_package.canonical(plan)
                (target/"plan.json").write_bytes(raw)
                with self.assertRaises(ValueError):
                    await deliver(target, hashlib.sha256(raw).hexdigest(), **options)
                self.assertEqual(check.call_count, 2)
