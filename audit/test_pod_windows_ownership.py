"""1.5: opt-in real Windows LocalServer, CPU bootstrap and health only.

Run with a full CPython with the server dependencies in site-packages:
    $env:WDV3_WINDOWS_OWNERSHIP = '1'
    python -B -m unittest -v audit.test_pod_windows_ownership

The disposable venv needs neither pip nor network access. Its .pth points to
the test interpreter's packages. For dependencies split across trusted local
directories set WDV3_WINDOWS_PACKAGES to their semicolon-separated paths.
"""
import os
from pathlib import Path
import secrets
import shutil
import sys
import sysconfig
from tempfile import mkdtemp
import unittest
import venv


@unittest.skipUnless(sys.platform == "win32" and os.getenv("WDV3_WINDOWS_OWNERSHIP") == "1",
                     "requires Windows and WDV3_WINDOWS_OWNERSHIP=1")
class WindowsOwnership(unittest.TestCase):
    def cleanup_environment(self):
        # No TemporaryDirectory finalizer: a failed shutdown may leave a
        # live interpreter using this directory even after the test is gone.
        if self.safe_to_remove:
            shutil.rmtree(self.root)

    def setUp(self):
        self.root = Path(mkdtemp(prefix="wdv3-ownership-")).resolve()
        self.safe_to_remove = True
        self.addCleanup(self.cleanup_environment)
        env = self.root / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=False).create(env)
        packages = os.getenv("WDV3_WINDOWS_PACKAGES", sysconfig.get_path("purelib"))
        paths = packages.split(os.pathsep)
        for value in paths:
            path = Path(value)
            self.assertTrue(path.is_absolute() and not path.drive.startswith("\\\\")
                            and not any(c in value for c in "\r\n") and path.is_dir())
        (env / "Lib/site-packages/ownership.pth").write_text(
            "\n".join(paths) + "\n", encoding="utf-8")
        self.launcher = env / "Scripts/python.exe"
        self.assertTrue(self.launcher.is_file())

    def test_direct(self):
        # A real CPython executable beside the redirector uses the same
        # pyvenv.cfg and .pth, even when base Python has no server packages.
        base = Path(sys._base_executable)
        direct = self.launcher.with_name("direct.exe")
        shutil.copyfile(base, direct)
        for pattern in ("python*.dll", "vcruntime*.dll"):
            for dll in base.parent.glob(pattern):
                shutil.copyfile(dll, direct.parent / dll.name)
        self.exercise(direct, launcher=False)

    def test_venv_launcher(self):
        self.exercise(self.launcher, launcher=True)

    def exercise(self, python, *, launcher):
        import psutil
        from audit.test_pod_client_pipeline import loopback_only
        from audit.test_pod_local_smoke import LocalSmokeTest
        from audit.test_pod_owned_lifecycle import _config
        from manager.pod_local import LocalServer
        from wdv3_server.contract import PROTOCOL

        self.enterContext(loopback_only())
        config = _config(self.root)
        self.server = LocalServer(python, timeout=180)
        old = None
        for generation in (1, 2):
            config.update(generation=generation, directory=str(self.root / f"session-{generation}"))
            with self.server as server:
                self.safe_to_remove = False
                ready = server.start(config)
                self.assertEqual(ready["generation"], generation)
                self.assertEqual(ready["session_id"], config["session_id"])
                current = server.transport
                launch = server._launch
                chain = launch.chain
                self.assertEqual(len(chain), 2 if launcher else 1)
                processes = [item.live() for item in chain]
                root, owner = processes[0], processes[-1]
                self.assertEqual(root.pid, launch.proc.pid)
                self.assertTrue(python.samefile(root.exe()))
                self.assertEqual(owner.pid, ready["pid"])
                if launcher:
                    self.assertNotEqual(owner.pid, root.pid)
                    self.assertEqual(owner.ppid(), root.pid)
                    self.assertGreaterEqual(owner.create_time(), root.create_time())
                for item, process in zip(chain, processes):
                    self.assertTrue(launch.job.contains(item.handle))
                    self.assertEqual(item.created, process.create_time())
                    self.assertFalse(any(current.token in arg for arg in process.cmdline()))
                tree = [root, *root.children(recursive=True)]
                self.assertIn(owner, tree)
                self.assertEqual(current.port, ready["port"])
                listeners = [(c.laddr.ip, c.pid) for c in psutil.net_connections(kind="tcp")
                             if c.status == psutil.CONN_LISTEN and c.laddr.port == current.port]
                self.assertEqual(listeners, [("127.0.0.1", owner.pid)])

                # The smoke helper verifies both listener and accepted socket
                # before writing the header, and requires an actual HTTP 401.
                LocalSmokeTest.assert_unauthorized(self)
                if old is not None:
                    # Windows may reuse the port. Authenticate against the
                    # verified current listener, not a presumed new address.
                    self.assertNotEqual(ready["journal_id"], previous_journal)
                    self.assertFalse(secrets.compare_digest(current.token, old.token))
                    with self.assertRaises(RuntimeError):
                        old.verify()
                    LocalSmokeTest.assert_unauthorized(self, old.token)
                self.assertEqual(current.request("GET", "/v1/health"), dict(
                    protocol=PROTOCOL, session_id=config["session_id"], generation=generation,
                    journal_id=ready["journal_id"], ready=True))
                old, previous_journal = current, ready["journal_id"]

            self.assertTrue(server.tree_empty)
            self.assertEqual(server.returncode, 0)
            self.assertEqual(launch.proc.returncode, 0)
            self.assertIsNone(server.transport)
            for process in tree:
                self.assertFalse(process.is_running(), f"still running: PID {process.pid}")
            self.safe_to_remove = True
            with self.assertRaises(RuntimeError):
                current.verify()
