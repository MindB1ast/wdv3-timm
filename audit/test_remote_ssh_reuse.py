"""Local filesystem and in-process delivery fixtures. No SSH or provider."""
from contextlib import chdir, nullcontext, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import remote_ssh as ssh


def pin(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def execute(script, data):
    output = StringIO()
    with patch("sys.stdin", StringIO(json.dumps(data))), redirect_stdout(output):
        exec(script, {})
    return json.loads(output.getvalue())


class Reuse(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.files = {"inputs/a.png": pin(b"image"), "models/wd/weights": pin(b"weights"),
                      "code/untrusted.py": pin(b"raise AssertionError")}
        self.plan = dict(schema="wdv3-remote-v1", kind="pilot", files=self.files, runtime={})
        raw = ssh.canonical(self.plan)
        self.old = sha256(raw).hexdigest()
        self.new = "b" * 64
        self.src, self.dst = (Path("wdv3-" + p) for p in (self.old, self.new))
        (self.src / "models/wd").mkdir(parents=True)
        (self.src / "inputs").mkdir()
        (self.src / "code").mkdir()
        (self.src / "plan.json").write_bytes(raw)
        (self.src / "models/wd/weights").write_bytes(b"weights")
        (self.src / "inputs/a.png").write_bytes(b"image")
        (self.src / "code/untrusted.py").write_bytes(b"raise AssertionError")
        self.files["models/revision"] = pin(b"new")
        self.terms = ssh.reuse_terms(self.old, self.new, self.plan)

    def copy(self):
        return execute(ssh.REUSE_SCRIPT, self.terms)

    def test_exact_files_independent_and_resumable(self):
        self.assertEqual(self.copy(), ["inputs/a.png", "models/wd/weights"])
        self.assertFalse((self.dst / "code").exists())
        self.assertFalse((self.dst / "plan.json").exists())
        self.assertFalse((self.dst / "models/revision").exists())
        self.assertEqual(self.copy(), [])
        target = self.dst / "models/wd/weights"
        self.assertEqual(target.stat().st_nlink, 1)
        (self.src / "models/wd/weights").write_bytes(b"changed")
        self.assertEqual(target.read_bytes(), b"weights")

    def test_missing_and_changed(self):
        (self.src / "inputs/a.png").unlink()
        (self.src / "models/wd/weights").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.copy()
        self.assertFalse(list(self.dst.rglob(".reuse-*")))
        self.assertFalse((self.dst / "models/wd/weights").exists())
        (self.src / "plan.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.copy()
        (self.src / "plan.json").unlink()
        self.assertEqual(self.copy(), [])

    def test_reject_links_and_traversal(self):
        os.link(self.src / "inputs/a.png", "linked")
        with self.assertRaises(ValueError):
            self.copy()
        Path("linked").unlink()
        for name in ("code/untrusted.py", "models/../code/untrusted.py", "/inputs/a.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                execute(ssh.REUSE_SCRIPT, dict(self.terms, files={name: pin(b"")}))
        for previous in ("../", self.new):
            with self.assertRaises(ValueError):
                ssh.reuse_terms(previous, self.new, self.plan)
        (self.dst / "inputs").mkdir(parents=True, exist_ok=True)
        os.link(self.src / "inputs/a.png", self.dst / "inputs/a.png")
        with self.assertRaises(ValueError):
            self.copy()

    async def test_pilot_approval_before_copy_and_sftp_fallback(self):
        rental = Mock()
        rental.destination.return_value = dict(instance_id="fixture", generation=3)
        rental.approved_gpu.return_value = "fixture"
        conn = Mock()
        conn.start_sftp_client.return_value = nullcontext(Mock())
        approvals = []
        commands = []
        sent = []

        async def query(_, cmd, data):
            if cmd == ssh.PROBE:
                return {"gpu": "fixture"}
            if cmd == ssh.SYNTHETIC:
                return execute(ssh.SYNTHETIC_SCRIPT, data)
            self.assertEqual(cmd, ssh.command(ssh.REUSE_SCRIPT))
            self.assertEqual(approvals[-1]["phase"], "pilot")
            self.assertEqual(approvals[-1]["reuse"], data)
            commands.append(cmd)
            return self.copy()

        async def sync(conn, sftp, directory, root, files, names, python, *, copied=()):
            self.assertNotIn("plan.json", self.plan["files"])
            self.assertEqual(files["plan.json"], dict(sha256=self.new, bytes=len(ssh.canonical(self.plan))))
            missing = sorted(set(names) - set(copied))
            sent.extend(missing)
            return missing

        self.enterContext(patch.object(ssh, "manifest", return_value=(self.plan, {"code/untrusted.py"})))
        self.enterContext(patch.object(ssh.remote_package, "verify_before_delivery", return_value=True))
        self.enterContext(patch.object(ssh, "pinned_connection", return_value=nullcontext(conn)))
        self.enterContext(patch.object(ssh, "query", query))
        self.enterContext(patch.object(ssh, "sync", sync))
        self.enterContext(patch.object(ssh, "check_runtime"))
        args = dict(host="fixture", port=22, user="fixture", key=None, fingerprint="fixture",
                    rental=rental, job={}, reuse_plan_sha256=self.old)
        with self.assertRaises(PermissionError):
            await ssh.deliver(".", self.new, **args, approve=lambda t: t["phase"] != "pilot")
        self.assertFalse(commands)
        self.assertFalse(self.dst.exists())
        (self.src / "inputs/a.png").unlink()
        receipt = await ssh.deliver(".", self.new, **args, approve=lambda t: approvals.append(t) or True)
        self.assertNotIn("reuse", approvals[0])
        self.assertEqual(receipt["approval_sha256"], ssh.digest(approvals[-1]))
        self.assertEqual(receipt["reuse"], self.terms)
        self.assertEqual(receipt["sent"], ["code/untrusted.py", "inputs/a.png", "models/revision", "plan.json"])

    async def test_copy_rechecked_before_acceptance(self):
        with patch.object(ssh, "query", return_value={}):
            with self.assertRaisesRegex(ValueError, "copy changed"):
                await ssh.sync(None, None, None, str(self.dst), self.files, ["inputs/a.png"],
                               copied=["inputs/a.png"])
