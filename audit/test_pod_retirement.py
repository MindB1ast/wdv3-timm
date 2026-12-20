from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from manager.locking import locked

from . import pod_retirement as retirement
from .remote_rental import Blocked, GPU, Rental, digest
from .test_remote_rental import Fake, P


class Retirement(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.fake = Fake()
        self.now = 100
        gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.rental = Rental(gpu, base / "journal", lambda: self.now)
        create = self.rental.terms("create", P)
        with self.assertRaisesRegex(Blocked, "independent watch"):
            self.rental.apply(create, "create " + digest(create))
        self.enterContext(locked(self.rental.path.with_suffix(".nonce.lock")))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.rental._watch_cycle("nonce")
        self.initial = self.rental.apply(create, "create " + digest(create))
        self.fake.nodes[0]["cost_so_far_kop"] = 7
        self.stopped = self.rental.finish("complete", self.initial["session"])
        self.terms = self.rental.terms("destroy", disposition="copy-verified")
        self.root = base / "copy"
        (self.root / "parts").mkdir(parents=True)
        self.data = {"index": b"synthetic", "parts/one": b"x" * (1024 * 1024 + 3)}
        self.manifest = {k: self.initial[k] for k in ("account", "id", "session", "generation")}
        self.manifest.update(complete=True, files={
            name: dict(size=len(data), sha256=sha256(data).hexdigest())
            for name, data in self.data.items()
        })
        self.pin = digest(self.manifest)
        self.simulator = retirement.SimulatedInstance(self.fake.account, self.fake.nodes[0])
        self.confirmation = self.challenge()
        for name, data in self.data.items():
            (self.root / name).write_bytes(data)

    def challenge(self, terms=None):
        return retirement.retirement_challenge(self.terms if terms is None else terms,
                                               self.initial["session"], self.pin)

    def check(self, *, simulate=False, **changes):
        args = dict(ownership="rented", rental=self.rental, terms=self.terms,
                    confirmation=self.confirmation, root=self.root,
                    manifest=self.manifest, trusted_digest=self.pin)
        with patch.object(self.rental, "gpu", None):
            if simulate:
                return retirement.simulate_pod_destroy(simulator=self.simulator, **{**args, **changes})
            return retirement.retirement_preflight(**{**args, **changes})

    def test_stop_and_positive_preflight_never_destroy(self):
        self.assertEqual(self.stopped["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
            self.assertIs(self.check(), True)
        self.assertEqual(self.fake.calls, ["create", "stop"])
        with self.rental.locked() as current:
            self.assertEqual(current, self.stopped)

    def test_own_hosts_never_touch_rental(self):
        with patch.object(self.rental, "locked", side_effect=AssertionError("journal access")):
            for mode in ("local", "remote", "owned", None):
                with self.subTest(mode=mode), self.assertRaises(Blocked):
                    self.check(ownership=mode)

    def test_separate_current_approval(self):
        for confirmation in (None, "", self.initial["approval"], "destroy " + digest(self.terms)):
            with self.subTest(confirmation=confirmation), self.assertRaises(Blocked):
                self.check(confirmation=confirmation)
        for key, value in dict(account="other", name="other", id="other", generation=2,
                               running_kop_h=606, stopped_kop_h=11, disposition="accept-loss",
                               issued=39, nonce="", action="start").items():
            terms = dict(self.terms, **{key: value})
            with self.subTest(field=key), self.assertRaises(Blocked):
                self.check(terms=terms, confirmation=self.challenge(terms))

    @unittest.skipUnless(os.name == "nt", "Windows handle identity")
    def test_windows_path_and_open_handle_identity(self):
        path = self.root / "index"
        with os.scandir(self.root) as entries, path.open("rb") as stream:
            entry = next(item for item in entries if item.name == "index")
            fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
            stats = dict(stat=path.stat(), fstat=os.fstat(stream.fileno()), entry=entry.stat())
            differences = {k: {source: getattr(info, k) for source, info in stats.items()}
                           for k in fields if len({getattr(info, k) for info in stats.values()}) > 1}
            stamp = retirement._windows_stamp(path)
            self.assertEqual(stamp, retirement._windows_stamp(path, stream.fileno()), differences)
            other = self.root / "same-bytes"
            other.write_bytes(self.data["index"])
            with other.open("rb") as second:
                self.assertNotEqual(stamp[:2], retirement._windows_stamp(other, second.fileno())[:2])

    def test_changed_session_or_valid_replacement_manifest_requires_new_approval(self):
        data = b"alternate"
        (self.root / "index").write_bytes(data)
        manifest = deepcopy(self.manifest)
        manifest["files"]["index"] = dict(size=len(data), sha256=sha256(data).hexdigest())
        with self.assertRaises(Blocked):
            self.check(simulate=True, manifest=manifest, trusted_digest=digest(manifest))
        (self.root / "index").write_bytes(self.data["index"])
        with self.rental.locked() as current:
            current["session"] = "replacement"
        manifest = dict(self.manifest, session="replacement")
        # Correct new digest but approval for the previous session.
        approval = retirement.retirement_challenge(self.terms, self.initial["session"], digest(manifest))
        with self.assertRaises(Blocked):
            self.check(simulate=True, manifest=manifest, trusted_digest=digest(manifest), confirmation=approval)
        self.assertEqual(self.simulator.calls, [])

    def test_simulation_gate_rechecks_copy_and_approval_then_allows_once(self):
        self.assertTrue(self.check())
        for args in (dict(ownership="owned"), dict(confirmation="destroy " + digest(self.terms)),
                     dict(manifest=None), dict(trusted_digest=None)):
            with self.assertRaises(Blocked):
                self.check(simulate=True, **args)
        (self.root / "index").write_bytes(b"corrupted")
        with self.assertRaises(Blocked):
            self.check(simulate=True)
        self.assertEqual(self.simulator.calls, [])
        (self.root / "index").write_bytes(self.data["index"])
        self.check(simulate=True)
        self.assertEqual(self.fake.nodes[0]["status"], "destroyed")
        with self.assertRaises(Blocked):
            self.check(simulate=True)
        self.assertEqual(self.simulator.calls, [("destroy", "n")])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_simulation_gate_checks_live_fake_after_hashing(self):
        verify = retirement._verify_file
        original = deepcopy(self.simulator.node)
        for key, value in dict(status="running", desired_state="running", cost_so_far_kop=8,
                               price=dict(original["price"], stopped_kop_h=11), currency="USD",
                               id="other", name="other", replaced_by="other").items():
            self.simulator.node = deepcopy(original)

            def intervene(*args):
                verify(*args)
                self.simulator.node[key] = value

            with self.subTest(field=key), patch.object(retirement, "_verify_file", intervene):
                with self.assertRaisesRegex(Blocked, "Simulated provider changed"):
                    self.check(simulate=True)
        self.assertEqual(self.simulator.calls, [])

    def test_unconfirmed_stop_or_billing(self):
        for key, value in dict(status="unknown", observed="running", desired="running", pending="stop",
                               compatible=False, billing_unverified=True, currency="USD", initial_cost=8,
                               cost_kop=True, disk_kop_h=None, disk_kop_day=1, session="other").items():
            with self.rental.locked() as current:
                current.update(self.stopped)
                current[key] = value
            with self.subTest(field=key), self.assertRaises(Blocked):
                self.check()

    def test_missing_stale_or_self_certified_manifest(self):
        for changes in (dict(manifest=None), dict(trusted_digest=None), dict(root=self.root / "absent")):
            with self.assertRaises(Blocked):
                self.check(**changes)
        for changes in (dict(complete=False), dict(files={}), dict(id="other"), dict(session="other"),
                        dict(account="other"), dict(generation=True), dict(generation=2)):
            manifest = dict(self.manifest, **changes)
            approval = retirement.retirement_challenge(self.terms, self.initial["session"], digest(manifest))
            with self.subTest(changes=changes), self.assertRaises(Blocked):
                self.check(manifest=manifest, trusted_digest=digest(manifest), confirmation=approval)
        forged = deepcopy(self.manifest)
        del forged["files"]["parts/one"]
        (self.root / "parts/one").unlink()
        (self.root / "parts").rmdir()
        with self.assertRaises(Blocked):
            self.check(manifest=forged)
        with self.assertRaises(Blocked):
            self.check()

    def test_integrity_and_exact_inventory(self):
        part = self.root / "parts/one"
        for content in (b"", self.data["parts/one"][:-1] + b"y", self.data["parts/one"] + b"x"):
            part.write_bytes(content)
            with self.assertRaises(Blocked):
                self.check()
        part.write_bytes(self.data["parts/one"])
        (self.root / "extra").touch()
        with self.assertRaises(Blocked):
            self.check()

    def test_hard_link(self):
        os.link(self.root / "index", self.root.parent / "alias")
        with self.assertRaises(Blocked):
            self.check()

    def test_opened_handle_must_match_even_with_identical_bytes(self):
        path = self.root / "index"
        other = self.root.parent / "other"
        other.write_bytes(self.data["index"])
        stamp = retirement._stamp(path, path.lstat())
        real_open = os.open
        with patch.object(os, "open", side_effect=lambda _, flags: real_open(other, flags)):
            with self.assertRaisesRegex(Blocked, "File changed on open"):
                retirement._verify_file(path, self.manifest["files"]["index"], stamp)

    def test_linked_directory(self):
        link = self.root / "parts"
        target = self.root.parent / "elsewhere"
        link.rename(target)
        junction = False
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt":
                self.skipTest(str(exc))
            import _winapi
            import stat

            _winapi.CreateJunction(str(target), str(link))
            junction = True
        try:
            if junction:
                self.assertEqual(link.lstat().st_reparse_tag, stat.IO_REPARSE_TAG_MOUNT_POINT)
            self.assertTrue(link.samefile(target))
            with self.assertRaises(Blocked):
                self.check()
        finally:
            if junction:
                link.rmdir()  # Remove only the mount point, never walk its contents.
            else:
                link.unlink()
        self.assertFalse(os.path.lexists(link))
        self.assertEqual((target / "one").read_bytes(), self.data["parts/one"])

    def test_change_during_streaming(self):
        verify = retirement._verify_file

        def intervene(*args):
            verify(*args)
            if args[0].name == "index":
                mutation()

        def restart():
            with self.rental.locked() as current:
                current["generation"] += 1

        def replace_copy():
            replacement = self.root.parent / "new"
            replacement.write_bytes(self.data["index"])
            replacement.replace(self.root / "index")

        for mutation in (replace_copy, lambda: setattr(self, "now", 161), restart):
            self.now = 100
            with self.subTest(mutation=mutation), patch.object(retirement, "_verify_file", intervene):
                with self.assertRaises(Blocked):
                    self.check()
