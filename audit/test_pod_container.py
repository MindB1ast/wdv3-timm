"""Host-side fixture checks only; these tests never run Docker or sshd."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manager.optimizer_data import image_identity
from wdv3_server.manifest import Memory, Original
from wdv3_server.prepare import identity
from . import pod_container as smoke


class ContainerInputs(unittest.TestCase):
    def test_synthetic_png_matches_canon(self):
        import io

        raw = smoke.png()
        entry = Original("1" * 32, hashlib.sha256(raw).hexdigest(), len(raw), "png", 1, 1)
        expected = hashlib.sha256(b"optimizer-rgba-v1\0" + b"\0\0\0\1" * 2 + b"\x10\x20\x30\xff").hexdigest()
        self.assertEqual(image_identity(raw)["pixel_sha256"], expected)
        self.assertEqual(identity(io.BytesIO(raw), entry, lambda: Memory(2 << 30, 0))["pixel_sha256"], expected)

    def test_cpu_dockerfile_permissions_and_offline_smoke_shape(self):
        text = (Path(__file__).resolve().parents[1] / "wdv3_server"
                / "Dockerfile").read_text(encoding="utf-8")
        copy_at = text.index("COPY __init__.py")
        norm_at = text.index("find /srv/wdv3_server -type d -exec chmod 0755")
        user_at = text.index("USER 10001:10001")
        self.assertLess(copy_at, norm_at)
        self.assertLess(norm_at, user_at)
        self.assertIn("find /srv/wdv3_server -type f -exec chmod 0644", text)
        self.assertIn("chown -R root:root /srv/wdv3_server", text)
        under_user = text[user_at:]
        self.assertIn("HOME=/nonexistent-home", under_user)
        self.assertIn("os.walk", under_user)
        self.assertIn("onerror=_err", under_user)
        self.assertIn("hashlib.file_digest", under_user)
        self.assertIn("import wdv3_server.__main__", under_user)
        self.assertIn("wdv3_server.lifecycle", under_user)
        self.assertNotIn(".rglob(", text)

    def test_cpu_smoke_body_executes_and_enumeration_error_raises(self):
        # Execute the walk/read portion of the exact CPU smoke body on a
        # temp fixture (final import lines excluded: they need the
        # image's FastAPI stack and are covered by the shape test).
        import ast
        import json
        import os
        import re

        text = (Path(__file__).resolve().parents[1] / "wdv3_server"
                / "Dockerfile").read_text(encoding="utf-8")
        match = re.search(r"exec\(chr\(10\)\.join\(\[(.*?)\]\)\)", text, re.S)
        self.assertIsNotNone(match)
        lines = ast.literal_eval("[" + match.group(1) + "]")
        lines = [line for line in lines if not line.startswith("import wdv3_server")]
        fixture = Path(self.enterContext(tempfile.TemporaryDirectory())) / "srv"
        (fixture / "wdv3_server" / "sub").mkdir(parents=True)
        (fixture / "wdv3_server" / "blocked").mkdir()
        (fixture / "wdv3_server" / "mod.py").write_bytes(b"z = 3\n")
        (fixture / "wdv3_server" / "sub" / "leaf.py").write_bytes(b"w = 4\n")

        def restore_permissions():
            for path in [fixture, *fixture.rglob("*")]:
                try:
                    os.chmod(path, 0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass

        self.addCleanup(restore_permissions)  # runs before tmp cleanup (LIFO)
        for path in fixture.rglob("*"):
            os.chmod(path, 0o444 if path.is_file() else 0o555)
        code = "\n".join(lines).replace('"/srv"', json.dumps(str(fixture)))
        real_access = os.access

        def fake_access(path, mode):
            return False if mode == os.W_OK else real_access(path, mode)

        with patch.object(os, "access", fake_access):
            exec(compile(code, "<cpu-smoke>", "exec"), {"__name__": "smoke"})
        real_scandir = os.scandir
        triggered = []

        def broken(path):
            if Path(path).name == "sub":
                triggered.append(str(path))
                raise PermissionError("injected enumeration failure")
            return real_scandir(path)

        with patch.object(os, "scandir", broken), \
                patch.object(os, "access", fake_access):
            with self.assertRaises(PermissionError):
                exec(compile(code, "<cpu-smoke>", "exec"), {"__name__": "smoke"})
        self.assertTrue(triggered)  # injection fired, not a real permission denial
        for line in text.splitlines():
            if line.startswith("RUN "):
                self.assertIn("--network=none", line)
        # Public API/CMD unchanged by the permissions fix.
        self.assertIn('ENTRYPOINT ["python", "-m", "wdv3_server"]', text)
        self.assertIn('CMD ["prepare", "/run/secrets/pod.json", '
                      '"/state/prepare/jobs.sqlite"]', text)

    def test_lock_stops_changed_file_before_build(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = work / "input"
        directory.mkdir()
        for pin in (smoke.SERVER / "requirements-linux.txt").read_text().splitlines():
            name, version = pin.split("==")
            wheel = directory / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
            wheel.write_bytes(pin.encode())
        lock = work / "lock"
        # A local test double, not a deployable artifact.
        info = dict(RepoDigests=["python@sha256:" + hashlib.sha256(b"fixture").hexdigest()], Id="fixture")
        with patch.object(smoke, "image_info", return_value=info), patch.object(smoke, "docker") as daemon:
            smoke.freeze(directory, lock)
            wheel.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "wheel lock mismatch"):
                smoke.build(directory, lock, work)
            daemon.assert_not_called()
        self.assertFalse(smoke.BASE.fullmatch("python:3.12-slim"))
