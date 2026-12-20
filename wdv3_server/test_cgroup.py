"""Synthetic proc and cgroup trees; no access to the machine's controllers."""
import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .runtime import cgroup_available


class CgroupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.member = self.root / "cgroup"
        self.table = self.root / "mountinfo"
        self.base = self.root / "custom memory"
        self.member.write_text("0::/tenant/job\n")
        self.mount()
        self.counters(self.base, "1000", "950")
        self.counters(self.base / "job", "max", "3")

    def mount(self, origin="/tenant", kind="cgroup2", options="rw"):
        point = self.base.as_posix().replace(" ", r"\040")
        self.table.write_text(f"21 1 0:27 {origin} {point} ro shared:3 - {kind} none {options}\n",
                              encoding="utf-8")

    def counters(self, path, limit, used, v1=False):
        path.mkdir(parents=True, exist_ok=True)
        (path / ("memory.limit_in_bytes" if v1 else "memory.max")).write_text(limit)
        (path / ("memory.usage_in_bytes" if v1 else "memory.current")).write_text(used)

    def probe(self, host=500):
        return cgroup_available(host, self.root, self.member)

    def test_standalone_and_namespace_coordinates(self):
        scope = {"Path": Path}
        exec(inspect.getsource(cgroup_available), scope)
        self.assertEqual(scope["cgroup_available"](500, self.root, self.member), 50)
        self.member.write_text("0::/job")
        self.assertEqual(self.probe(20), 20)
        self.assertEqual(self.probe(), 50)
        self.member.write_text("0::/")
        self.assertEqual(self.probe(), 50)

    def test_unrelated_mount_names_are_opaque(self):
        extra = "24 1 0:32 / /данные\u2028каталог rw - tmpfs none rw\n".encode()
        self.table.write_bytes(extra + b"25 1 0:33 / /bad\xff rw - tmpfs none rw\n"
                               + self.table.read_bytes())
        self.assertEqual(self.probe(), 50)

    def test_live_proc_pid_and_descriptor_mount_ids(self):
        self.table.write_text("11 1 0:15 / /proc rw - proc proc rw\n"
                              "21 1 0:27 /tenant /visible ro - cgroup2 none rw\n")
        self.member.write_text("0::/different/view")
        procs = self.base / "cgroup.procs"
        procs.write_text("123\n")
        paths = {"/proc/self/cgroup": self.member, "/visible": self.base}
        descriptors = {}
        overrides = {}
        original_open = Path.open

        def track_open(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            descriptors[stream.fileno()] = path
            return stream

        def simulated_path(name):
            if name.startswith("/proc/self/fdinfo/"):
                path = descriptors[int(name.rsplit("/", 1)[1])]
                mount = 11 if path in (self.table, self.member) else 21
                info = self.root / "fdinfo"
                info.write_text(f"pos:\t0\nmnt_id:\t{overrides.get(path, mount)}\n")
                return info
            return paths.get(name, Path(name))

        scope = {"Path": simulated_path}
        exec(inspect.getsource(cgroup_available), scope)
        probe = scope["cgroup_available"]
        with patch.object(Path, "open", track_open), patch.object(os, "getpid", return_value=123), \
                patch.object(os, "readlink", return_value="123") as link:
            self.assertEqual(probe(500), 50)
            for path in (self.table, self.member, procs, self.base / "memory.max",
                         self.base / "memory.current"):
                with self.subTest(path=path), patch.dict(overrides, {path: 99}), \
                        self.assertRaisesRegex(ValueError, "^cgroup_invalid$"):
                    probe(500)
            link.return_value = "124"
            with self.assertRaisesRegex(ValueError, "^cgroup_invalid$"):
                probe(500)
            link.return_value = "123"
            procs.write_text("1234\n")
            with self.assertRaisesRegex(ValueError, "^cgroup_invalid$"):
                probe(500)

    def test_unbounded_visible_tree_never_implies_host_capacity(self):
        (self.base / "memory.max").write_text("max")
        for member in ("/", "/job", "/tenant/job"):
            self.member.write_text("0::" + member)
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, "^cgroup_unbounded$"):
                self.probe()
        self.counters(self.base / "job", "200", "10")
        self.assertEqual(self.probe(5), 5)
        (self.base / "memory.max").unlink()
        with self.assertRaisesRegex(OSError, "^cgroup_missing$"):
            self.probe()

    def test_v1_unlimited_sentinel_is_not_a_finite_limit(self):
        self.mount("/tenant", "cgroup", "rw,memory")
        self.member.write_text("4:memory:/")
        self.counters(self.base, "9223372036854771712", "1000", True)
        with self.assertRaisesRegex(ValueError, "^cgroup_unbounded$"):
            self.probe()

    def test_v1_hybrid_uses_memory_mount_and_all_ancestors(self):
        self.mount("/tenant", "cgroup", "rw,cpu,memory")
        self.member.write_text("0::/elsewhere\n4:cpu,memory:/tenant/job/worker\n")
        self.counters(self.base, "9223372036854771712", "1000", True)
        self.counters(self.base / "job", "200", "190", True)
        self.counters(self.base / "job/worker", "400", "20", True)
        self.assertEqual(self.probe(), 10)
        (self.base / "job/memory.usage_in_bytes").write_text("210")
        self.assertEqual(self.probe(), 0)
        self.mount("/tenant", "cgroup", "rw,name=memory")
        with self.assertRaises(ValueError):
            self.probe()

    def test_only_true_v2_root_can_lack_limits(self):
        self.mount("/")
        self.member.write_text("0::/job/child")
        self.counters(self.base / "job/child", "200", "180")
        (self.base / "memory.max").unlink()
        (self.base / "memory.current").unlink()
        (self.base / "cgroup.controllers").write_text("cpu memory")
        self.assertEqual(self.probe(), 20)
        (self.base / "job/child/memory.max").write_text("max")
        with self.assertRaisesRegex(ValueError, "^cgroup_unbounded$"):
            self.probe()
        (self.base / "job/memory.max").unlink()
        with self.assertRaisesRegex(OSError, "^cgroup_missing$"):
            self.probe()
        self.member.write_text("0::/")
        with self.assertRaisesRegex(OSError, "^cgroup_missing$"):
            self.probe()

    def test_root_pid_proof_requires_exact_stable_membership(self):
        self.member.write_text("0::/other/view")
        procs = self.base / "cgroup.procs"
        pid = str(os.getpid())
        for value in ("", pid + "1", pid + "\n" + pid, "other\n" + pid):
            procs.write_text(value)
            with self.assertRaises(ValueError):
                self.probe()
        procs.write_text("0\n" + pid + "\n")
        self.assertEqual(self.probe(), 50)
        with patch.object(os, "getpid", side_effect=[int(pid), int(pid) + 1]):
            with self.assertRaises(ValueError):
                self.probe()
        (self.base / "other/view").mkdir(parents=True)
        with self.assertRaises(OSError):
            self.probe()

    def test_ambiguous_path_mount_and_overmount(self):
        alternate = self.base / "tenant/job"
        alternate.mkdir(parents=True)
        with self.assertRaises(ValueError):
            self.probe()
        alternate.rmdir()
        original = self.table.read_text(encoding="utf-8")
        self.table.write_text(original * 2, encoding="utf-8")
        with self.assertRaises(ValueError):
            self.probe()
        point = self.base.as_posix().replace(" ", r"\040")
        self.table.write_text(original + f"22 21 0:28 / {point}/job ro - tmpfs none rw\n",
                              encoding="utf-8")
        with self.assertRaises(ValueError):
            self.probe()

    def test_untrusted_input_never_reaches_diagnostics_or_pid_fallback(self):
        (self.base / "cgroup.procs").write_text(str(os.getpid()))
        for row in ("0::/../private", "0::/a/./b", "0:://share", "0::/job/",
                    "0::/a//b", "0::/C:/private", r"0::/a\..\b", "0::/a/.. /b",
                    "0::/job\n0::/", "1:cpu:/", "malformed"):
            self.member.write_text(row)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "^cgroup_invalid$"):
                self.probe()

    def test_invalid_or_substituted_counter(self):
        current = self.base / "memory.current"
        for value in ("-1", "1_0", "private", "18446744073709551616"):
            current.write_text(value)
            with self.assertRaisesRegex(ValueError, "^cgroup_invalid$"):
                self.probe()
        current.unlink()
        current.hardlink_to(self.base / "job/memory.current")
        with self.assertRaises(ValueError):
            self.probe()

    def test_symlinked_leaf(self):
        try:
            (self.base / "alias").symlink_to(self.base / "job", target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks unavailable")
        self.member.write_text("0::/alias")
        with self.assertRaises(ValueError):
            self.probe()
