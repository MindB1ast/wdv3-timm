"""3.1.1: owned CPU lifecycle and real SSH forwarding on ONE machine.

Opt in with WDV3_LOCAL_PYTHON pointing to the full Python installation.
WDV3_OWNED_SSH_PATH optionally names three absolute dependency directories
separated by os.pathsep, for the SSH test worker alone.
The listener only accepts direct-tcpip. Separate-host acceptance still needs
an authorized Linux host, pinned remote launch and health, normal and interrupted
session teardown with confirmed remote exit, and evidence on both hosts of no
provider credentials, API traffic, billing, machine Stop or Destroy.
"""
import importlib.util
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import unittest
from dataclasses import asdict
from http.client import HTTPResponse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("WDV3_LOCAL_PYTHON")
SSH_PATH = os.environ.get("WDV3_OWNED_SSH_PATH")


@unittest.skipUnless(PYTHON, "set WDV3_LOCAL_PYTHON to the full Python executable")
class OwnedLifecycle(unittest.TestCase):
    def exercise(self, route):
        # Start Manager itself without inherited credentials, including on Linux
        # where clearing os.environ would leave the initial /proc environment.
        python = Path(PYTHON)
        self.assertTrue(python.is_absolute() and python.is_file())
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "PATH", "PATHEXT",
                                         "TEMP", "TMP", "TMPDIR") if k in os.environ}
        if os.name == "nt" and route == "ssh":
            # System OpenSSH and its companion ssh-keygen need Windows account
            # and system paths even when using a disposable private profile.
            windows = ("ProgramData", "USERNAME", "USERDOMAIN", "SystemDrive", "ComSpec")
            env.update({k: os.environ[k] for k in windows if k in os.environ})
        if route == "ssh" and SSH_PATH:
            paths = [Path(p) for p in SSH_PATH.split(os.pathsep)]
            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertTrue(path.is_absolute() and not path.drive.startswith("\\\\")
                                and path.is_dir(), "expected a local absolute SSH dependency directory")
            env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        with TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            if os.name == "nt":
                from audit.pod_ssh_fixture import _private_acl
                _private_acl(home)
            else:
                self.assertEqual(home.stat().st_mode & 0o077, 0)
            env.update(HOME=str(home), USERPROFILE=str(home), PYTHONNOUSERSITE="1")
            subprocess.run([sys.executable, "-B", "-m", "audit.test_pod_owned_lifecycle",
                            "--worker", route, str(python)], cwd=ROOT, env=env,
                           stdin=subprocess.DEVNULL, check=True, timeout=240)

    def test_local(self):
        self.exercise("local")

    @unittest.skipUnless((SSH_PATH or importlib.util.find_spec("asyncssh")) and shutil.which("ssh"),
                         "requires AsyncSSH and OpenSSH")
    def test_owned_ssh_loopback_interrupted(self):
        self.exercise("ssh")


def _config(root):
    from manager.optimizer_contract import validate_profile
    from wdv3_server.manifest import MIB, Original
    from wdv3_server.test_cuda_service import CSV, PROFILE, WD_CONFIG

    # Same bootstrap inputs as test_standalone. No usable weights or job.
    wd = root / "vit"
    wd.mkdir()
    (wd / "selected_tags.csv").write_bytes(CSV)
    (wd / "config.json").write_text(json.dumps(WD_CONFIG), encoding="utf-8")
    (wd / "model.safetensors").write_bytes(b"fixture")
    return dict(session_id=secrets.token_hex(16), generation=1, device="cpu",
                directory=str(root / "session"), wd_models=str(wd), yolo_models=str(root),
                workspace=dict(ram=MIB, vram=0), profile=validate_profile(PROFILE),
                entries=[asdict(Original("a" * 32, "b" * 64, 10, "jpg", 2, 2))])


def _interrupt_forward(check, tunnel, channels, expected):
    """Break only our disposable OpenSSH process, with a second GET incomplete."""
    from manager.pod_transport import _Pipe

    with subprocess.Popen(tunnel.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        deadline = threading.Timer(10, proc.kill)
        deadline.start()
        try:
            head = (f"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{tunnel.api_port}\r\n"
                    f"Authorization: Bearer {tunnel.token}\r\n").encode("ascii")
            proc.stdin.write(head + b"\r\n")
            proc.stdin.flush()
            with HTTPResponse(_Pipe(proc.stdout)) as reply:
                reply.begin()
                check.assertEqual(reply.status, 200)
                check.assertFalse(reply.will_close)
                check.assertEqual(json.loads(reply.read(8192)), expected)
                check.assertEqual(channels, [tunnel.api_port] * 2)
                proc.stdin.write(head)
                proc.stdin.flush()
                check.assertIsNone(proc.poll())
                proc.kill()
                check.assertNotEqual(proc.wait(timeout=5), 0)
        finally:
            deadline.cancel()
            proc.kill()


def _worker(route, python):
    # sys.path is initialized. Do not pass dependency paths to any children.
    os.environ.pop("PYTHONPATH", None)
    from audit import remote_rental, remote_rental_gpu, remote_rental_stop
    from audit.test_pod_client_pipeline import HOST, loopback_only, ssh_listener
    from manager.pod_local import LocalServer
    from manager.pod_transport import SSHTransport
    from wdv3_server.contract import PROTOCOL

    check = unittest.TestCase()
    check.assertIn(route, ("local", "ssh"))
    check.assertFalse("GPUNZ_API_KEY" in os.environ)
    forbidden = Mock(side_effect=AssertionError("provider or rental accessed"))
    with TemporaryDirectory() as tmp, loopback_only(), \
            patch.object(remote_rental_gpu, "request", forbidden), \
            patch.object(remote_rental_gpu, "_provider_request", forbidden), \
            patch.object(remote_rental_gpu.GPU, "__init__", forbidden), \
            patch.object(remote_rental_stop, "_run", forbidden), \
            patch.object(remote_rental.Rental, "__init__", forbidden):
        root = Path(tmp).resolve()
        config = _config(root)
        with LocalServer(python, timeout=180) as server:
            ready = server.start(config)
            owner = server._launch.chain[-1].live()
            check.assertEqual(owner.pid, ready["pid"])
            for process in server._launch.chain:
                check.assertFalse("GPUNZ_API_KEY" in process.live().environ())
            local = server.transport
            expected = dict(protocol=PROTOCOL, session_id=config["session_id"],
                            generation=1, journal_id=ready["journal_id"], ready=True)
            check.assertEqual(local.request("GET", "/v1/health"), expected)
            if route == "ssh":
                with ssh_listener(root, local.port) as (port, pin, channels):
                    known = root / "known_hosts"
                    known.write_text(f"[{HOST}]:{port} {pin}\n", encoding="ascii")
                    tunnel = SSHTransport(HOST, "fixture", port, local.port,
                                          root / "pod-key", known, local.token)
                    # The Python socket guard does not cover the OpenSSH child.
                    check.assertEqual(tunnel.command()[-5:], [
                        "-p", str(port), "-W", f"{HOST}:{local.port}", f"fixture@{HOST}"])
                    server.verify()
                    check.assertEqual(tunnel.request("GET", "/v1/health"), expected)
                    check.assertEqual(channels, [local.port])
                    _interrupt_forward(check, tunnel, channels, expected)
                    check.assertEqual(tunnel.request("GET", "/v1/health"), expected)
                    check.assertEqual(channels, [local.port] * 3)
                    check.assertEqual(local.request("GET", "/v1/health"), expected)
        check.assertTrue(server.tree_empty)
        check.assertEqual(server.returncode, 0)
        check.assertFalse(owner.is_running())
        check.assertIsNone(server.transport)
        with check.assertRaises(RuntimeError):
            local.verify()
        check.assertFalse((root / "session" / "models").exists())
        forbidden.assert_not_called()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
