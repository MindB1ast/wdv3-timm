"""Synthetic release and real v2 protocols over in-memory SSH peers only."""
from contextlib import contextmanager
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from manager.locking import locked
from wdv3_server.contract import digest
from . import pod_tenant_live_setup as setup, test_pod_tenant_preflight as fixture
from . import remote_rental as rentals
from .pod_deploy_tenant import TenantPython, launch_manifest
from .remote_rental import Blocked
from .test_pod_rental_matrix import BillingProvider, QUOTE, provider
from .test_pod_tenant_transfer import _Peer


class LiveSetupTests(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.PreflightTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.ssh.identity.touch()
        self.fake = BillingProvider()
        now = time.time()
        self.r = rentals.Rental(provider(self.fake), f.base / "rental", lambda: now)
        self.enterContext(locked(self.r.path.with_suffix(".nonce.lock")))
        with patch.object(rentals.os, "getpid", return_value=999999):
            self.r._watch_cycle("nonce")
        quote = replace(QUOTE, prepare_s=100, work_s=700, budget_kop=800)
        terms = self.r.terms("create", quote)
        self.r.apply(terms, "create " + rentals.digest(terms))
        with patch.object(rentals.os, "getpid", return_value=999999):
            self.initial = self.r._watch_cycle("nonce")
        self.fake.nodes[0]["ssh"].update(host=f.ssh.host, user=f.ssh.user)
        f.binding = dict(instance_id=self.initial["id"], session=self.initial["session"],
                         generation=self.initial["generation"], deadline=self.initial["deadline"])
        self.options = f.options.copy()
        del self.options["confirmation"], self.options["deadline"]
        self.options.update(initial=self.initial, expected_binding_sha256=digest(f.binding),
                            prepare_deadline=time.monotonic() + 60)
        up, down = setup.budget(f.tenant._config, f.plan["wire_bytes"], self.options["expected_wire_bytes"])
        self.series = replace(f.series, install_bytes=up, setup_download=down,
                              portions=tuple(replace(p, archive_bytes=1 << 20) for p in f.series.portions))
        f.spawn.side_effect = self.peer

    def peer(self, *args, **kwargs):
        with self.r.locked() as state:
            self.assertEqual(state["claimed"], self.initial["session"])
            self.assertEqual(state["installation"], dict(session=state["session"], bytes=self.series.install_bytes))
        f = self.f
        approval = self.options["approval"]
        match f.spawn.call_count:
            case 1:
                ack = [approval["receiver_sha256"], approval["destination"], f.plan]
                return _Peer(setup.delivery._encode(ack) + b"\n")
            case 2:
                return f.install_peer(*args, **kwargs)
            case 3:
                return _Peer(setup.remote._READY_V2 + setup.delivery._encode(f.receipt) + b"\n")
            case 4:
                return f.observation_peer(*args, **kwargs)
            case _:
                self.fail("unexpected SSH retry")

    @contextmanager
    def guard(self):
        with self.r.guard(expected=self.r._binding(self.initial)) as instance_id:
            self.assertEqual(instance_id, self.initial["id"])
            yield instance_id

    def prepare(self, **changes):
        f = self.f
        options = dict(self.options, expected_series_sha256=self.series.approval(self.initial))
        return setup.prepare(f.tenant, self.series, f.binding, f.ssh, *f.inputs,
                             f.base / "journals", **(options | changes))

    def execute(self, run, **changes):
        opts = dict(rental=self.r, instance_id=self.initial["id"], deadline=time.time() + 30)
        return run(**(opts | changes))

    def test_exact_budget_four_exchanges_no_launch_or_replay(self):
        f = self.f
        run = self.prepare()
        f.spawn.assert_not_called()
        with self.guard() as node:
            result = self.execute(run, instance_id=node)
            self.assertEqual(self.fake.calls, ["create"])
            with self.assertRaises(ValueError):
                self.execute(run)
            with self.assertRaises(FileExistsError):
                self.execute(self.prepare())
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.assertEqual(result["binding"], digest(f.binding))
        self.assertEqual(result["venv_sha256"], digest("venv"))
        with self.assertRaisesRegex(Blocked, "not verified"):
            f.tenant.check_launch(self.series)
        self.assertEqual(f.spawn.call_count, 4)

    def test_bad_pins_and_inventory_before_ssh(self):
        for key in ("expected_series_sha256", "expected_binding_sha256", "expected_environment_sha256",
                    "expected_journals_sha256", "expected_launch_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.prepare(**{key: digest("different")})
        for changes in (dict(uid=True), dict(volume="/other"), dict(expected_wire_bytes=1),
                        dict(slot_refs=self.options["slot_refs"][::-1]),
                        dict(expected_journal_ids=self.options["expected_journal_ids"][::-1]),
                        dict(approval=self.options["approval"] | {"receiver_sha256": digest("other")})):
            with self.assertRaises(ValueError):
                self.prepare(**changes)
        self.f.ssh.identity.unlink()
        with self.assertRaises(ValueError):
            self.prepare()
        self.f.spawn.assert_not_called()

    def test_each_direction_reserved_before_ssh(self):
        original = self.series
        for key in ("install_bytes", "setup_download"):
            self.series = replace(original, **{key: getattr(original, key) - 1})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.prepare()
        self.f.spawn.assert_not_called()

    def test_recheck_under_guard(self):
        with self.assertRaises(Blocked):
            self.execute(self.prepare())
        with self.guard():
            with self.assertRaises(ValueError):
                self.execute(self.prepare(), deadline=time.time() + 60)
            run = self.prepare()
            self.f.binding["generation"] += 1
            with self.assertRaises(ValueError):
                self.execute(run)
        self.f.spawn.assert_not_called()
        self.assertFalse(list(self.f.base.glob("tenant-*")))

    def test_quote_download_includes_portions(self):
        self.series = replace(self.series, setup_download=self.initial["quote"]["plan"]["download_bytes"])
        with self.assertRaisesRegex(Blocked, "traffic budget"):
            self.prepare()
        self.f.spawn.assert_not_called()

    def test_destination_time_reduces_reservation_window(self):
        self.series = replace(self.series, setup_s=100)
        run = self.prepare()
        now = self.r.clock()
        destination = self.r.destination

        def delayed(*args):
            binding = destination(*args)
            self.r.clock = lambda: now + 2
            return binding

        with self.guard(), patch.object(setup, "time", wraps=time) as clock, \
                patch.object(self.r, "destination", side_effect=delayed), \
                patch.object(self.r, "installation_limits", wraps=self.r.installation_limits) as limits:
            clock.time.side_effect = lambda: max(self.r.clock(), time.time()) if limits.call_count == 2 else self.r.clock()
            clock.monotonic.side_effect = lambda: time.monotonic() + (self.r.clock() - now)
            self.execute(run, deadline=now + 98.25)
            self.assertEqual([call.args[2] for call in limits.call_args_list], [99, 97])
            self.assertIn("reserve", limits.call_args.kwargs)
        self.assertEqual(self.f.spawn.call_count, 4)

    def test_rounded_deadline_must_leave_preparation_margin(self):
        self.series = replace(self.series, setup_s=100)
        run = self.prepare()
        with self.assertRaisesRegex(Blocked, "Insufficient supervised preparation time"), \
                self.guard(), patch.object(setup, "time", wraps=time) as clock:
            clock.time.return_value = self.r.clock()
            self.execute(run, deadline=self.r.clock() + 99.25)
        self.f.spawn.assert_not_called()
        with self.r.locked() as state:
            self.assertNotIn("installation", state)

    def test_destination_mismatch_before_reservation(self):
        self.fake.nodes[0]["ssh"]["host"] = "elsewhere"
        with self.assertRaisesRegex(Blocked, "destination mismatch"), self.guard():
            self.execute(self.prepare())
        self.f.spawn.assert_not_called()
        with self.r.locked() as state:
            self.assertNotIn("installation", state)
            self.assertEqual(state["reason"], "failure")

    def test_failed_destination_check_consumes_entire_binding(self):
        first = self.prepare()
        f, series = self.f, self.series
        root = "/data/next/root"
        config = dict(f.tenant._config, directory=root + "/sessions/" + "4"*32,
                      wd_models=root + "/models/wd", yolo_models=root + "/models/yolo")
        launch = launch_manifest(root, series.image_sha256, f.env, config, series.portions,
                                 series.ram_bytes, series.disk_bytes)
        f.tenant = TenantPython(root=root, installation_sha256=series.image_sha256,
                                environment=f.env, config=config, manifest=launch)
        self.series = replace(series, resources_sha256=digest(config), launch_sha256=digest(launch))
        second = self.prepare(approval=self.options["approval"] | {"destination": "/data/next"},
                              expected_directory=config["directory"], expected_launch_sha256=digest(launch))
        with self.assertRaises(FileExistsError), self.guard():
            with patch.dict(self.fake.nodes[0]["ssh"], host="other"), self.assertRaises(Blocked):
                self.execute(first)
            self.execute(second)
        f.spawn.assert_not_called()

    def test_prior_reservation_refused(self):
        with self.assertRaises(ValueError), self.guard():
            limits = self.r.installation_limits(self.f.binding, 1, 5)
            self.r.installation_limits(self.f.binding, 1, 5, reserve=limits)
            self.execute(self.prepare())
        self.f.spawn.assert_not_called()

    def test_unknown_delivery_claim_survives_failure(self):
        self.f.spawn.side_effect = OSError("no reply")
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"), self.guard():
            self.execute(self.prepare())
        with self.r.locked() as state:
            self.assertEqual(state["reason"], "failure")
            self.assertEqual(state["installation"]["bytes"], self.series.install_bytes)
        marker = self.r.path.with_name("tenant-" + digest(self.r._binding(self.initial)))
        self.assertTrue(marker.is_dir())
        self.assertEqual(self.fake.calls, ["create", "stop"])
        self.f.spawn.assert_called_once()

    def test_expired_monotonic_window_after_delivery(self):
        run = self.prepare()
        with self.guard(), patch.object(setup, "time") as clock:
            clock.time.return_value = time.time()
            clock.monotonic.side_effect = lambda: time.monotonic() + 50 * self.f.spawn.call_count
            with self.assertRaises(ValueError):
                self.execute(run)
        self.f.spawn.assert_called_once()

    def test_replaced_lease_after_install_stops_publication(self):
        def peer(*args, **kwargs):
            reply = self.peer(*args, **kwargs)
            if self.f.spawn.call_count == 2:
                self.f.binding["generation"] += 1
            return reply

        self.f.spawn.side_effect = peer
        with self.assertRaises(ValueError), self.guard():
            self.execute(self.prepare())
        self.assertEqual(self.f.spawn.call_count, 2)
