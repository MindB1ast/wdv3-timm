"""Stub tests for the bundle preparation route: no real downloads.

The runner is injected: pip/apt invocations are recorded and faked with
tiny dummy files. Real execution stays Linux-only and is not exercised
here beyond the platform refusal.
"""
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from audit import pod_cuda_bundles, pod_cuda_debs
from audit.pod_cuda_bundles import (
    BundleRefusal, UncertainPublication, _glib_package, prepare)
from audit.pod_cuda_image import _select_debs

SNAPSHOT = "20250101T000000Z"
DEB_NAMES = ("libgl1_1.0_amd64.deb", "libglvnd0_1.0_amd64.deb",
             "libglx-mesa0_1.0_amd64.deb", "libgomp1_1.0_amd64.deb",
             "libffi8_1.0_amd64.deb")


def _fake_lock(base, glib="libglib2.0-0"):
    wheel_bodies = {
        "torch-2.7.1+cu126-cp311-cp311-manylinux_2_28_x86_64.whl":
            b"fake torch wheel\n",
        "pillow-11.3.0-cp311-cp311-manylinux_2_28_x86_64.whl":
            b"fake pillow wheel\n",
    }
    lock = {
        "schema": "pod-cuda-linux-lock-v1", "python": "3.11", "cuda": "12.6",
        "base": "python:3.11-slim@sha256:" + "a" * 64,
        "native_libs": {"packages": [
            "libgl1", "libglvnd0", "libglx0|libglx-mesa0",
            "libglib2.0-0|libglib2.0-0t64", "libgomp1"]},
        "wheels": {
            "torch==2.7.1+cu126": [
                "torch-2.7.1+cu126-cp311-cp311-manylinux_2_28_x86_64.whl",
                hashlib.sha256(
                    wheel_bodies[
                        "torch-2.7.1+cu126-cp311-cp311-manylinux_2_28_x86_64.whl"]
                ).hexdigest()],
            "pillow==11.3.0": [
                "pillow-11.3.0-cp311-cp311-manylinux_2_28_x86_64.whl",
                hashlib.sha256(
                    wheel_bodies[
                        "pillow-11.3.0-cp311-cp311-manylinux_2_28_x86_64.whl"]
                ).hexdigest()],
        },
    }
    path = base / "fake.lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    deb_bodies = {name: f"fake deb {name}\n".encode()
                  for name in (*DEB_NAMES, f"{glib}_1.0_amd64.deb")}
    return path, wheel_bodies, deb_bodies


def _mount_host(argv, target):
    suffix = ":" + target
    for index, arg in enumerate(argv[:-1]):
        if arg == "-v" and argv[index + 1].endswith(suffix):
            return Path(argv[index + 1][:-len(suffix)])
        if arg == "-v" and argv[index + 1].endswith(suffix + ":ro"):
            return Path(argv[index + 1][:-len(suffix) - 3])
    raise AssertionError(f"no bind mount for {target} in {argv}")


def _fake_rename_noreplace(src, dst):
    """Test-side stand-in for Linux renameat2(RENAME_NOREPLACE) only.

    Production code has no os.rename fallback; on this Windows host the
    stubbed route patches just this seam with equivalent no-clobber
    semantics (refuse if destination exists, else rename).
    """
    if os.path.lexists(dst):
        raise FileExistsError(f"destination exists: {dst}")
    os.rename(src, dst)


def _stub_runner(wheel_bodies, deb_bodies, tamper_wheel=None, deb_hook=None,
                 wheel_hook=None):
    calls = []

    def runner(argv):
        calls.append(list(argv))
        if "pip" in argv and "download" in argv:
            dest = _mount_host(argv, "/out")
            dest.mkdir(parents=True, exist_ok=True)
            for name, body in wheel_bodies.items():
                (dest / name).write_bytes(
                    b"tampered\n" if name == tamper_wheel else body)
            if wheel_hook is not None:
                wheel_hook(dest)
        elif "--download-only" in " ".join(argv):
            debs = _mount_host(argv, "/debs")
            debs.mkdir(parents=True, exist_ok=True)
            for name, body in deb_bodies.items():
                (debs / name).write_bytes(body)
            if deb_hook is not None:
                deb_hook(debs)
        return 0

    runner.calls = calls
    return runner


class PodCudaDebsBuildx(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.debs = self.root / "buildx" / "debs"
        self.record = self.root / "buildx" / "record" / "debs-preparation.json"

    def test_buildx_debs_plan_has_no_filesystem_context(self):
        plan = pod_cuda_debs.prepare(debs=self.debs, record=self.record)
        command = plan["command"]
        self.assertEqual(command[:3], ["docker", "buildx", "build"])
        self.assertEqual(command[-1], "-")
        self.assertNotIn("--build-context", command)
        self.assertNotIn("--allow", command)
        self.assertNotIn("--secret", command)
        dockerfile = plan["stdin"]
        base = pod_cuda_bundles.load_lock()[0]["base"]
        self.assertIn(f"FROM {base} AS download", dockerfile)
        self.assertIn(f"FROM {base} AS checked", dockerfile)
        self.assertIn("Suites: trixie trixie-updates", dockerfile)
        self.assertIn("Suites: trixie-security", dockerfile)
        self.assertIn("debian/20261218T000000Z", dockerfile)
        self.assertIn("Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg", dockerfile)
        self.assertIn("Dir::State::status=/var/lib/dpkg/status", dockerfile)
        self.assertIn("APT::Update::Error-Mode=any update", dockerfile)
        self.assertIn("AllowUnauthenticated=false", dockerfile)
        checked = dockerfile.split(" AS checked\n", 1)[1]
        self.assertIn(
            "RUN --network=none dpkg --unpack /debs/*.deb && dpkg --configure -a && "
            'audit_output="$(dpkg --audit)" && if [ -n "$audit_output" ]; then '
            """printf '%s\\n' "$audit_output" >&2; exit 1; fi && apt-get check\n""",
            checked,
        )
        self.assertNotIn("apt-get install", checked)
        self.assertIn("COPY --from=checked /debs/ /", dockerfile)
        self.assertFalse(self.debs.parent.exists())

    @patch.object(pod_cuda_bundles, "_rename_noreplace", _fake_rename_noreplace)
    def test_buildx_debs_publishes_separate_pin_only_after_success(self):
        _, _, bodies = _fake_lock(self.root, glib="libglib2.0-0t64")

        def fake_build(command, dockerfile, stage):
            self.assertIn("libglib2.0-0t64", dockerfile)
            self.assertEqual(command[command.index("--output") + 1],
                             f"type=local,dest={stage}")
            self.assertFalse(self.debs.exists())
            self.assertFalse(self.record.exists())
            for name, body in bodies.items():
                (stage / name).write_bytes(body)

        def failed_build(command, dockerfile, stage):
            fake_build(command, dockerfile, stage)
            raise subprocess.CalledProcessError(1, command)

        args = {"debs": self.debs, "record": self.record, "execute": True}
        with self.assertRaises(subprocess.CalledProcessError):
            pod_cuda_debs.prepare(**args, runner=failed_build)
        self.assertFalse(self.debs.exists())
        self.assertFalse(self.record.exists())
        self.assertEqual(list(self.debs.parent.glob(".debs-stage-*")), [])

        result = pod_cuda_debs.prepare(**args, runner=fake_build)["record"]
        record = json.loads(self.record.read_text("utf-8"))
        self.assertEqual(result, record)
        pin = record["deb_sums_sha256"]
        self.assertEqual(record["debs"], _select_debs(self.debs, pin))
        self.assertEqual(set(record["debs"]), set(bodies))
        with self.assertRaisesRegex(BundleRefusal, "already exists"):
            pod_cuda_debs.prepare(**args, runner=fake_build)

    def test_buildx_runner_refuses_low_ram_before_starting_docker(self):
        refusal = LowRamRefusal("reserve_below_minimum", "low RAM", {})
        with patch.object(LowRamMonitor, "preflight", side_effect=refusal), \
                patch.object(pod_cuda_debs.subprocess, "run") as docker:
            with self.assertRaises(LowRamRefusal):
                pod_cuda_debs._run_buildx(["docker"], "FROM scratch\n", self.root)
        docker.assert_not_called()


class PodCudaBundles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        # Production publication is Linux renameat2-only; stub that one
        # seam with equivalent NOREPLACE semantics for this Windows host.
        self.enterContext(patch.object(
            pod_cuda_bundles, "_rename_noreplace", _fake_rename_noreplace))

    def _paths(self, name):
        base = self.root / name
        return {"wheelhouse": base / "wheelhouse", "debs": base / "debs",
                "record": base / "record" / "preparation.json"}

    def test_dry_run_plan_creates_nothing(self):
        paths = self._paths("dry")
        result = prepare(wheelhouse=paths["wheelhouse"], debs=paths["debs"],
                         record=paths["record"], snapshot_date=SNAPSHOT)
        self.assertTrue(result["dry_run"])
        plan = result["plan"]
        pip_command = plan["wheelhouse"]["commands"][0]
        self.assertEqual(pip_command[:2], ["docker", "run"])
        self.assertIn("--pull=never", pip_command)
        self.assertIn(plan["lock_base"], pip_command)
        self.assertIn("download", pip_command)
        self.assertIn("-I", pip_command)
        self.assertIn("https://pypi.org/simple", pip_command)
        self.assertIn("https://download.pytorch.org/whl/cu126", pip_command)
        self.assertEqual(plan["snapshot"]["glib_package"], "libglib2.0-0")
        script = plan["debs"]["commands"][0][-1]
        self.assertIn("VERSION_ID", script)
        self.assertIn("--download-only", script)
        self.assertIn("libglib2.0-0", script)
        self.assertIn("AllowUnauthenticated=false", script)
        self.assertIn("dpkg --print-architecture", script)
        self.assertIn("debian-archive-keyring.gpg", script)
        self.assertIn("Acquire::Check-Valid-Until=false", script)
        self.assertIn("/apt-state/lists/partial", script)
        sources = plan["debs"]["sources_content"]
        self.assertTrue(sources.startswith("Types: deb\n"))
        self.assertIn(f"URIs: https://snapshot.debian.org/archive/debian/{SNAPSHOT}", sources)
        self.assertIn("Suites: bookworm", sources)
        self.assertIn("Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg", sources)
        self.assertNotIn("\ndeb http", sources)
        # Dry-run commands show execute-time staging placeholders; the
        # record parent is never a mount source and nothing is created.
        joined = " ".join(pip_command)
        self.assertIn("<wheelhouse-staging>:/out", joined)
        self.assertIn("<private-input-staging>:/record:ro", joined)
        self.assertNotIn(str(paths["record"].parent), joined)
        self.assertEqual(plan["wheelhouse"]["requirements_file"],
                         "requirements-download.lock")
        self.assertEqual(plan["debs"]["sources_file"], "snapshot.sources")
        self.assertIn("suite_check_commands", plan["snapshot"])
        self.assertFalse(paths["wheelhouse"].exists())
        self.assertFalse(paths["debs"].exists())
        self.assertFalse(paths["record"].exists())
        self.assertFalse(paths["record"].parent.exists())

    def test_snapshot_date_and_suite_validation(self):
        paths = self._paths("bad")
        with self.assertRaisesRegex(ValueError, "snapshot date"):
            prepare(wheelhouse=paths["wheelhouse"], debs=paths["debs"],
                    record=paths["record"], snapshot_date="2025-01-01")
        with self.assertRaisesRegex(ValueError, "Debian suite"):
            _glib_package("11")

    def test_execute_with_stub_runner_builds_bundles_and_record(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("exec")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        result = prepare(lock_path, wheelhouse=paths["wheelhouse"],
                         debs=paths["debs"], record=paths["record"],
                         snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertFalse(result["dry_run"])
        record = result["record"]
        self.assertEqual(record["snapshot"]["date"], SNAPSHOT)
        self.assertEqual(set(record["wheels"]), {"torch", "pillow"})
        self.assertTrue(paths["record"].is_file())
        self.assertEqual(
            {path.name for path in paths["wheelhouse"].iterdir()},
            set(wheel_bodies))
        sums = (paths["debs"] / "SHA256SUMS").read_bytes()
        self.assertNotIn(b"\r", sums)
        self.assertTrue(sums.endswith(b"\n"))
        self.assertEqual(
            hashlib.sha256(sums).hexdigest(), record["deb_sums_sha256"])
        # The consumer side accepts the bundle under its strict parser.
        records = _select_debs(paths["debs"], record["deb_sums_sha256"])
        self.assertEqual(set(records), set(deb_bodies))
        joined_calls = [" ".join(call) for call in runner.calls]
        self.assertTrue(any("pip" in call and "download" in call
                            for call in joined_calls))
        self.assertTrue(any("--download-only" in call for call in joined_calls))
        for call in runner.calls:
            self.assertEqual(call[:5], ["docker", "run", "--rm", "--pull=never",
                                        "--platform=linux/amd64"])
            self.assertNotIn("/var/run/docker.sock", " ".join(call))

    def test_execute_tampered_wheel_refused_and_no_record(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("tampered")
        runner = _stub_runner(wheel_bodies, deb_bodies,
                              tamper_wheel=next(iter(wheel_bodies)))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertFalse(paths["record"].exists())

    def test_execute_disjoint_paths_and_no_record_overwrite(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        runner = _stub_runner(wheel_bodies, deb_bodies)
        overlapping = self.root / "record" / "wheelhouse"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            prepare(lock_path, wheelhouse=overlapping,
                    debs=self.root / "debs",
                    record=self.root / "record" / "preparation.json",
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertEqual(runner.calls, [])

        paths = self._paths("occupied")
        paths["record"].parent.mkdir(parents=True)
        paths["record"].write_text("previous receipt\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists \\(no overwrite\\)"):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertEqual(paths["record"].read_text("utf-8"), "previous receipt\n")
        self.assertEqual(runner.calls, [])

    def test_symlink_output_path_refused(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        target = self.root / "elsewhere"
        target.mkdir()
        link = self.root / "wheelhouse-link"
        runner = _stub_runner(wheel_bodies, deb_bodies)

        def attempt():
            with self.assertRaisesRegex(ValueError, "symlink"):
                prepare(lock_path, wheelhouse=link, debs=self.root / "debs",
                        record=self.root / "record" / "preparation.json",
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
            self.assertEqual(runner.calls, [])

        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            # No symlink privilege on this host: simulate the link at the
            # Path.is_symlink seam so the refusal path still executes.
            real_is_symlink = Path.is_symlink

            def fake_is_symlink(self):
                return real_is_symlink(self) or str(self) == str(link)

            with patch.object(Path, "is_symlink", fake_is_symlink):
                attempt()
        else:
            attempt()

    def test_execute_mounts_only_private_input_and_suite_check_first(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("inputmount")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        prepare(lock_path, wheelhouse=paths["wheelhouse"],
                debs=paths["debs"], record=paths["record"],
                snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # Suite/architecture verified before any download call.
        self.assertIn("VERSION_ID", " ".join(runner.calls[0]))
        download_at = next(i for i, call in enumerate(runner.calls)
                           if "download" in call)
        self.assertLess(0, download_at)
        # Only the private per-run input dir is mounted at /record --
        # never record.parent -- and it is gone after the run.
        inputs = {_mount_host(call, "/record") for call in runner.calls
                  if any(arg.endswith(":/record:ro") for arg in call)}
        self.assertEqual(len(inputs), 1)
        input_dir = inputs.pop()
        self.assertNotEqual(input_dir, paths["record"].parent)
        self.assertTrue(input_dir.name.startswith("pod-cuda-input-"))
        self.assertFalse(input_dir.exists())
        # Nothing but the record itself was ever written beside it.
        self.assertEqual({p.name for p in paths["record"].parent.iterdir()},
                         {"preparation.json"})

    def test_record_is_published_strictly_last(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("order")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        events = []
        real_rename, real_link = pod_cuda_bundles._rename_noreplace, os.link

        def fake_rename(src, dst):
            events.append("rename")
            return real_rename(src, dst)

        def fake_link(src, dst):
            events.append("link")
            return real_link(src, dst)

        with patch.object(pod_cuda_bundles, "_rename_noreplace",
                          side_effect=fake_rename), \
                patch("os.link", side_effect=fake_link):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # Both bundle renames commit before the record link (commit marker).
        self.assertEqual(events, ["rename", "rename", "link"])
        self.assertTrue(paths["record"].is_file())

    def test_publish_failure_leaves_incomplete_bundle_without_record(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("pubfail")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        real_rename = pod_cuda_bundles._rename_noreplace
        calls = []

        def flaky_rename(src, dst):
            calls.append(dst)
            if len(calls) == 2:  # debs publish fails after wheels renamed
                raise OSError("injected rename failure")
            return real_rename(src, dst)

        with patch.object(pod_cuda_bundles, "_rename_noreplace",
                          side_effect=flaky_rename):
            with self.assertRaisesRegex(OSError, "injected rename failure"):
                prepare(lock_path, wheelhouse=paths["wheelhouse"],
                        debs=paths["debs"], record=paths["record"],
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # No commit marker, and the just-published wheelhouse is *left
        # in place* (never deleted by preparation): an incomplete,
        # recordless bundle stays for operator reconciliation.  Staging
        # dirs and the private input dir are still cleaned.
        self.assertFalse(paths["record"].exists())
        self.assertEqual({p.name for p in paths["wheelhouse"].iterdir()},
                         set(wheel_bodies))
        self.assertFalse(paths["debs"].exists())
        for parent in (paths["wheelhouse"].parent, paths["debs"].parent):
            self.assertEqual(
                [p.name for p in parent.iterdir()
                 if p.name.startswith((".wheelhouse-stage-", ".debs-stage-"))],
                [])
        for call in runner.calls:
            if any(arg.endswith(":/record:ro") for arg in call):
                self.assertFalse(_mount_host(call, "/record").exists())

    def test_fsyncs_every_wheel_and_deb_before_publish(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("fsyncfiles")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        events = []
        real_fsync_file = pod_cuda_bundles._fsync_file
        real_rename = pod_cuda_bundles._rename_noreplace

        def fake_fsync_file(path):
            events.append(("fsync", Path(path).name))
            return real_fsync_file(path)

        def fake_rename(src, dst):
            events.append(("rename", Path(dst).name))
            return real_rename(src, dst)

        with patch.object(pod_cuda_bundles, "_fsync_file",
                          side_effect=fake_fsync_file), \
                patch.object(pod_cuda_bundles, "_rename_noreplace",
                             side_effect=fake_rename):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        fsynced = {name for kind, name in events if kind == "fsync"}
        self.assertTrue(set(wheel_bodies) <= fsynced)
        self.assertTrue(set(deb_bodies) <= fsynced)
        first_rename = next(i for i, (kind, _) in enumerate(events)
                            if kind == "rename")
        self.assertTrue(all(i < first_rename
                            for i, (kind, _) in enumerate(events)
                            if kind == "fsync"))

    def test_fsync_failure_after_rename_leaves_published_dir(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("fsyncfail")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        real_fsync_dir = pod_cuda_bundles._fsync_dir

        def flaky_fsync_dir(path):
            if Path(path).resolve() == paths["wheelhouse"].resolve():
                raise OSError("injected dest fsync failure")
            return real_fsync_dir(path)

        with patch.object(pod_cuda_bundles, "_fsync_dir",
                          side_effect=flaky_fsync_dir):
            with self.assertRaisesRegex(OSError, "injected dest fsync failure"):
                prepare(lock_path, wheelhouse=paths["wheelhouse"],
                        debs=paths["debs"], record=paths["record"],
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # The rename already happened; a post-rename fsync failure must
        # not delete the published directory.  It stays as an incomplete,
        # recordless bundle for the operator.
        self.assertEqual({p.name for p in paths["wheelhouse"].iterdir()},
                         set(wheel_bodies))
        self.assertFalse(paths["debs"].exists())
        self.assertFalse(paths["record"].exists())

    def test_failure_leaves_substituted_directory_untouched(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("substituted")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        real_rename = pod_cuda_bundles._rename_noreplace
        calls = []

        def substituting_rename(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                # Foreign actor replaces the just-published wheelhouse
                # directory before the failing debs publish/rollback.
                shutil.rmtree(paths["wheelhouse"])
                paths["wheelhouse"].mkdir()
                (paths["wheelhouse"] / "sentinel.txt").write_text(
                    "foreign\n", encoding="utf-8")
                raise OSError("injected rename failure")
            return real_rename(src, dst)

        with patch.object(pod_cuda_bundles, "_rename_noreplace",
                          side_effect=substituting_rename):
            with self.assertRaisesRegex(OSError, "injected rename failure"):
                prepare(lock_path, wheelhouse=paths["wheelhouse"],
                        debs=paths["debs"], record=paths["record"],
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # No rollback deletion exists anymore: the foreign directory is
        # left untouched for the operator -- never deleted, never followed.
        self.assertEqual(
            (paths["wheelhouse"] / "sentinel.txt").read_text("utf-8"),
            "foreign\n")
        self.assertFalse(paths["record"].exists())
        self.assertFalse(paths["debs"].exists())

    def test_record_parent_fsync_failure_after_link_is_uncertain(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("uncertain")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        real_fsync_dir = pod_cuda_bundles._fsync_dir

        def flaky_fsync_dir(path):
            if Path(path).resolve() == paths["record"].parent.resolve() \
                    and paths["record"].exists():
                raise OSError("injected record-parent fsync failure")
            return real_fsync_dir(path)

        with patch.object(pod_cuda_bundles, "_fsync_dir",
                          side_effect=flaky_fsync_dir):
            with self.assertRaisesRegex(UncertainPublication, "uncertain"):
                prepare(lock_path, wheelhouse=paths["wheelhouse"],
                        debs=paths["debs"], record=paths["record"],
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
        # Explicit uncertain outcome: record and both bundles are kept
        # (no rollback after the link), staging is still cleaned.
        self.assertTrue(paths["record"].is_file())
        self.assertEqual({p.name for p in paths["wheelhouse"].iterdir()},
                         set(wheel_bodies))
        self.assertTrue((paths["debs"] / "SHA256SUMS").is_file())
        for parent in (paths["wheelhouse"].parent, paths["debs"].parent):
            self.assertEqual(
                [p.name for p in parent.iterdir()
                 if p.name.startswith((".wheelhouse-stage-", ".debs-stage-"))],
                [])

    def test_deb_staging_unexpected_entries_refused_before_write(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)

        def stray(dest):
            (dest / "notes.txt").write_text("not a deb\n")

        def preexisting_sums(dest):
            (dest / "SHA256SUMS").write_text("planted\n")

        for name, hook in (("stray", stray), ("sums", preexisting_sums)):
            with self.subTest(case=name):
                paths = self._paths(f"unexpected-{name}")
                runner = _stub_runner(wheel_bodies, deb_bodies, deb_hook=hook)
                with self.assertRaisesRegex(ValueError, "unexpected entry"):
                    prepare(lock_path, wheelhouse=paths["wheelhouse"],
                            debs=paths["debs"], record=paths["record"],
                            snapshot_date=SNAPSHOT, execute=True, runner=runner)
                self.assertFalse(paths["record"].exists())
                self.assertFalse(paths["debs"].exists())
                self.assertFalse(paths["wheelhouse"].exists())

    def test_sha256sums_symlink_refused_and_target_untouched(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("sumlink")
        outside = self.root / "outside-target.txt"
        outside.write_text("keep-me\n", encoding="utf-8")

        def plant(dest):
            (dest / "SHA256SUMS").symlink_to(outside)

        runner = _stub_runner(wheel_bodies, deb_bodies, deb_hook=plant)
        try:
            with self.assertRaisesRegex(ValueError, "unexpected entry"):
                prepare(lock_path, wheelhouse=paths["wheelhouse"],
                        debs=paths["debs"], record=paths["record"],
                        snapshot_date=SNAPSHOT, execute=True, runner=runner)
        except OSError:
            self.skipTest("no symlink privilege on this host")
        self.assertEqual(outside.read_text("utf-8"), "keep-me\n")
        self.assertFalse(paths["record"].exists())
        self.assertFalse(paths["debs"].exists())

    def test_existing_wheelhouse_destination_refused_before_runner(self):
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("occupied-wheelhouse")
        paths["wheelhouse"].mkdir(parents=True)
        (paths["wheelhouse"] / "previous.whl").write_bytes(b"previous\n")
        runner = _stub_runner(wheel_bodies, deb_bodies)
        with self.assertRaisesRegex(ValueError, "already exists \\(no overwrite\\)"):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertEqual(runner.calls, [])
        self.assertEqual(
            (paths["wheelhouse"] / "previous.whl").read_bytes(), b"previous\n")
        self.assertFalse(paths["record"].exists())

    def test_concurrent_empty_destination_refused_and_preserved(self):
        # An empty destination that appears after the fresh check (here:
        # created by the pip step) is a refusal at publish time and is
        # left exactly as found -- never rmdir'd, never replaced.
        lock_path, wheel_bodies, deb_bodies = _fake_lock(self.root)
        paths = self._paths("concurrent")

        def plant_empty_dest(_stage):
            paths["wheelhouse"].mkdir(parents=True, exist_ok=True)

        runner = _stub_runner(wheel_bodies, deb_bodies,
                              wheel_hook=plant_empty_dest)
        with self.assertRaisesRegex(ValueError, "already exists \\(no overwrite\\)"):
            prepare(lock_path, wheelhouse=paths["wheelhouse"],
                    debs=paths["debs"], record=paths["record"],
                    snapshot_date=SNAPSHOT, execute=True, runner=runner)
        self.assertTrue(paths["wheelhouse"].is_dir())
        self.assertEqual(list(paths["wheelhouse"].iterdir()), [])
        self.assertFalse(paths["debs"].exists())
        self.assertFalse(paths["record"].exists())
        for parent in (paths["wheelhouse"].parent, paths["debs"].parent):
            self.assertEqual(
                [p.name for p in parent.iterdir()
                 if p.name.startswith((".wheelhouse-stage-", ".debs-stage-"))],
                [])

    @unittest.skipUnless(sys.platform == "win32",
                         "platform refusal is only observable off Linux")
    def test_execute_requires_linux_without_runner(self):
        paths = self._paths("platform")
        with self.assertRaisesRegex(BundleRefusal, "requires a Linux host"):
            prepare(wheelhouse=paths["wheelhouse"], debs=paths["debs"],
                    record=paths["record"], snapshot_date=SNAPSHOT,
                    execute=True)


@unittest.skipUnless(
    sys.platform == "linux",
    "real renameat2 syscall is Linux-only; on Windows this class is "
    "skipped honestly and a Linux success is never simulated")
class LinuxRenameNoReplaceTests(unittest.TestCase):
    """Real production ``_rename_noreplace`` syscall on temp directories.

    This class deliberately does *not* patch ``_rename_noreplace`` (the
    Windows stub route in ``PodCudaBundles.setUp`` does not apply here):
    it exercises the actual Linux ``renameat2(RENAME_NOREPLACE)`` call.
    On non-Linux hosts the class skips as a whole.
    """

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def _stage(self, name, body):
        stage = self.root / name
        stage.mkdir()
        (stage / "sentinel.txt").write_text(body, encoding="utf-8")
        return stage

    def test_real_syscall_moves_preserving_inode(self):
        src = self._stage("src", "winner\n")
        dst = self.root / "dst"
        identity = (os.stat(src).st_dev, os.stat(src).st_ino)
        pod_cuda_bundles._rename_noreplace(src, dst)
        self.assertFalse(src.exists())
        self.assertEqual((dst / "sentinel.txt").read_text("utf-8"), "winner\n")
        self.assertEqual((os.stat(dst).st_dev, os.stat(dst).st_ino), identity)

    def test_real_syscall_refuses_existing_empty_target(self):
        src = self._stage("src", "mine\n")
        dst = self.root / "dst"
        dst.mkdir()  # existing *empty* target: still a refusal, untouched
        with self.assertRaises(OSError) as caught:
            pod_cuda_bundles._rename_noreplace(src, dst)
        self.assertEqual(caught.exception.errno, errno.EEXIST)
        self.assertTrue(dst.is_dir())
        self.assertEqual(list(dst.iterdir()), [])
        self.assertEqual((src / "sentinel.txt").read_text("utf-8"), "mine\n")

    def test_two_competing_publications_exactly_one_winner(self):
        src_a = self._stage("src-a", "A\n")
        src_b = self._stage("src-b", "B\n")
        dst = self.root / "dst"
        identities = {tag: (os.stat(src).st_dev, os.stat(src).st_ino)
                      for tag, src in (("a", src_a), ("b", src_b))}
        bodies = {"a": "A\n", "b": "B\n"}
        barrier = threading.Barrier(2)
        outcomes = {}

        def publish(tag, src):
            barrier.wait(timeout=10)
            try:
                pod_cuda_bundles._rename_noreplace(src, dst)
                outcomes[tag] = "ok"
            except OSError as error:
                outcomes[tag] = error.errno

        threads = [threading.Thread(target=publish, args=(tag, src))
                   for tag, src in (("a", src_a), ("b", src_b))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len(outcomes), 2)
        self.assertIn("ok", outcomes.values())
        self.assertIn(errno.EEXIST, outcomes.values())
        winner = next(tag for tag, outcome in outcomes.items()
                      if outcome == "ok")
        loser = next(tag for tag in outcomes if tag != winner)
        loser_src = src_a if loser == "a" else src_b
        # Exactly one winner owns the destination (same inode it had as
        # staging); the loser's staging directory and contents are
        # preserved untouched -- never merged, deleted, or replaced.
        self.assertEqual((os.stat(dst).st_dev, os.stat(dst).st_ino),
                         identities[winner])
        self.assertEqual((dst / "sentinel.txt").read_text("utf-8"),
                         bodies[winner])
        self.assertTrue(loser_src.is_dir())
        self.assertEqual((loser_src / "sentinel.txt").read_text("utf-8"),
                         bodies[loser])


if __name__ == "__main__":
    unittest.main()
