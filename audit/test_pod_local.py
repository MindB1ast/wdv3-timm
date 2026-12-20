"""Controller doubles plus one Linux-only, offline subreaper integration test."""
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from manager import pod_local as local
from Scripts.low_ram_monitor import REASON_RESERVE, REASON_TELEMETRY, LowRamRefusal


class LocalServerTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(session_id="a" * 32, generation=1, device="cpu",
                           directory=str(Path("work").absolute()),
                           wd_models=str(Path("wd").absolute()), yolo_models=str(Path("yolo").absolute()),
                           workspace=dict(ram=1, vram=0),
                           entries=[], profile={})
        self.ready = dict(pid=30, port=49152, session_id="a" * 32, generation=1,
                          device="cpu", journal_id="b" * 32, plan_sha256="c" * 64,
                          versions_sha256="d" * 64)
        self.health = dict(protocol="pod-compute-v1", session_id="a" * 32, generation=1,
                           journal_id="b" * 32, ready=True)
        self.root = Mock(pid=30)
        self.root.create_time.return_value = 10
        self.root.ppid.return_value = 20
        supervisor = Mock(pid=20)
        supervisor.create_time.return_value = 9
        self.processes = {20: supervisor, 30: self.root}
        self.listener = SimpleNamespace(pid=30, status=local.psutil.CONN_LISTEN,
                                        laddr=SimpleNamespace(ip="127.0.0.1", port=49152))
        self.sock = Mock()
        self.sock.gettimeout.return_value = 5
        self.sock.getpeername.return_value = ("127.0.0.1", 49152)
        self.sock.getsockname.return_value = ("127.0.0.1", 50123)
        self.peer = SimpleNamespace(pid=30, status=local.psutil.CONN_ESTABLISHED,
                                    laddr=self.sock.getpeername(), raddr=self.sock.getsockname())
        self.listeners = [self.listener, self.peer]
        self.proc = Mock(pid=20)
        self.proc.poll.return_value = None
        self.proc.wait.return_value = 0
        self.status = b"PID 30\nEMPTY\nEXIT 0\n"
        self.raw = None
        self.requests = []
        self.transport = Mock(side_effect=self.connect)
        self.api = Mock()
        self.api.OpenProcess.side_effect = lambda access, inherit, pid: pid + 100
        self.api.WAIT_TIMEOUT = 258
        self.api.WAIT_OBJECT_0 = 0
        self.api.GetExitCodeProcess.return_value = 0
        self.api.WaitForSingleObject.side_effect = lambda handle, ms: 258 if ms == 0 else 0
        self.enterContext(patch.dict(sys.modules, {
            "manager.pod_loopback": SimpleNamespace(LoopbackTransport=self.transport),
            "_winapi": self.api,
        }))
        self.enterContext(patch.object(local, "_WINDOWS", False))
        self.job = self.enterContext(patch.object(local, "_WindowsJob")).return_value
        self.job.active.return_value = 0
        self.job.contains.return_value = True
        self.enterContext(patch.object(local.os, "getsid", return_value=20, create=True))
        self.enterContext(patch.object(local.os, "getpgid", return_value=20, create=True))
        self.enterContext(patch.object(local.psutil, "Process", side_effect=self.processes.__getitem__))
        self.enterContext(patch.object(local.psutil, "net_connections", return_value=self.listeners))
        self.monitor = self.enterContext(patch.object(local, "LowRamMonitor")).return_value
        self.popen = self.enterContext(patch.object(local.subprocess, "Popen", side_effect=self.spawn))
        self.enterContext(patch.object(local.secrets, "token_hex",
                                       side_effect=[x * 64 for x in "12345678"]))
        self.server = local.LocalServer(Path("python"))

    def spawn(self, *args, **kwargs):
        self.proc.stderr = io.BytesIO(self.status)
        self.proc.stdin = io.BytesIO()
        self.proc.stdout = io.BytesIO(self.raw if self.raw is not None else
                                      json.dumps(self.ready).encode() + b"\n")
        return self.proc

    def connect(self, *, port, token, node, verify):
        def request(method, path):
            verify()
            verify(self.sock)
            self.requests.append((method, path))
            return self.health

        return SimpleNamespace(node=node, request=request)

    def launcher(self):
        local._WINDOWS = True
        self.proc.pid = 30
        child = self.processes[40] = Mock(pid=40)
        child.parent.return_value = self.root
        child.ppid.return_value = 30
        child.create_time.return_value = 11
        self.ready["pid"] = self.listener.pid = self.peer.pid = 40
        return child

    def no_signals(self):
        for process in [self.proc, *self.processes.values()]:
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
            process.send_signal.assert_not_called()

    def test_direct_private_channel_and_revoke(self):
        with patch.dict(local.os.environ, {"PYTHONPATH": "foreign", "API_KEY": "private"}):
            with self.server as server:
                self.assertEqual(server.start(self.config), self.ready)
                args, options = self.popen.call_args
                self.assertEqual(args[0], [str(Path("python").absolute()), "-I", "-S", "-B",
                                           str(Path(local.__file__).with_name("pod_supervisor.py"))])
                self.assertFalse(options["shell"])
                self.assertTrue(options["start_new_session"])
                self.assertEqual(options["cwd"], Path(__file__).resolve().parents[1])
                self.assertEqual(options["stderr"], subprocess.PIPE)
                for key in ("API_KEY", "PYTHONPATH"):
                    self.assertNotIn(key, options["env"])
                self.assertNotIn("1" * 64, repr(self.popen.call_args))
                line = self.proc.stdin.getvalue()
                self.assertEqual(line.count(b"\n"), 1)
                self.assertEqual(json.loads(line), dict(token="1" * 64, config=self.config))
                old = server.transport
                self.assertEqual(old.node, server.node)
                self.assertEqual(server.node, "2" * 64)
                self.assertEqual(self.requests, [("GET", "/v1/health")])
        self.assertTrue(self.proc.stdin.closed)
        self.proc.wait.assert_called_once()
        self.server.close()
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.config["generation"] = self.ready["generation"] = self.health["generation"] = 2
        with self.server:
            self.server.start(self.config)
            self.assertNotEqual(old.node, self.server.node)
            self.assertNotEqual(self.transport.call_args.kwargs["token"], "1" * 64)
            with self.assertRaises(RuntimeError):
                old.request("POST", "/v1/jobs")
        self.assertEqual(len(self.requests), 2)
        self.no_signals()

    def test_windows_launcher_and_reused_interpreter_pid(self):
        child = self.launcher()
        with self.server:
            self.server.start(self.config)
            child.create_time.return_value = 12
            with self.assertRaises(RuntimeError):
                self.server.transport.request("POST", "/v1/jobs")
            child.create_time.return_value = 11
            self.api.WaitForSingleObject.side_effect = lambda h, ms: 0 if h == 140 or ms else 258
            with self.assertRaises(RuntimeError):
                self.server.transport.request("POST", "/v1/jobs")
        self.assertEqual(self.requests, [("GET", "/v1/health")])
        self.assertEqual(self.popen.call_args.kwargs["creationflags"], 4)
        self.job.attach.assert_called_once_with(self.proc)
        self.job.active.assert_called_once()
        self.job.close.assert_called_once()
        self.assertEqual([c.args[0] for c in self.api.CloseHandle.call_args_list], [140, 130])
        self.no_signals()

    def test_unrelated_interpreter(self):
        child = self.launcher()
        child.parent.return_value = None
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.transport.assert_not_called()
        self.no_signals()

    def test_related_pid_outside_job_cannot_receive_health(self):
        self.launcher()
        self.job.contains.side_effect = lambda handle: handle == 130
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.transport.assert_not_called()
        self.no_signals()

    def test_foreign_port_before_health(self):
        self.listener.pid = 80
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.transport.assert_not_called()
        self.assertTrue(self.proc.stdin.closed)
        self.no_signals()

    def test_foreign_accepted_socket_despite_owned_listener(self):
        self.peer.pid = 80
        # A separate connection accepted by our server is not evidence.
        self.listeners.append(SimpleNamespace(pid=30, status=local.psutil.CONN_ESTABLISHED,
                                              laddr=self.peer.laddr, raddr=("127.0.0.1", 50124)))
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.assertEqual(self.requests, [])
        self.assertTrue(self.proc.stdin.closed)
        self.no_signals()

    def test_accept_delay_and_missing_peer_deadline(self):
        with self.server:
            self.server.start(self.config)
            with patch.object(local.psutil, "net_connections",
                              side_effect=[[self.listener], self.listeners]), \
                    patch.object(local.time, "sleep") as pause:
                self.server.verify(self.sock)
                pause.assert_called_once()
            self.listeners.remove(self.peer)
            now = [10.0]

            def expire(_):
                now[0] += 1

            with patch.object(local.time, "monotonic", side_effect=lambda: now[0]), \
                    patch.object(local.time, "sleep", side_effect=expire):
                with self.assertRaises(TimeoutError):
                    self.server.verify(self.sock)
            self.assertEqual(self.requests, [("GET", "/v1/health")])

    def test_late_connection_table_cannot_authorize_write(self):
        with self.server:
            self.server.start(self.config)
            now = [10.0]

            def slow_table(kind):
                now[0] += 5
                return self.listeners

            with patch.object(local.time, "monotonic", side_effect=lambda: now[0]), \
                    patch.object(local.psutil, "net_connections", side_effect=slow_table):
                with self.assertRaises(TimeoutError):
                    self.server.transport.request("POST", "/v1/jobs")
            self.assertEqual(self.requests, [("GET", "/v1/health")])

    def test_timed_out_scan_occupies_one_slot_across_servers_until_return(self):
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        result = Mock()
        result.put.side_effect = lambda _: finished.set()

        def stalled(kind):
            entered.set()
            release.wait()
            return []  # Must not be reused by the next verification.

        def expire(timeout):
            self.assertTrue(entered.wait(timeout))
            raise local.queue.Empty

        result.get.side_effect = expire
        other = local.LocalServer(Path("python"))
        with self.server, other:
            self.server.start(self.config)
            second = Mock(pid=20)
            second.poll.return_value = None
            second.wait.return_value = 0
            with patch.object(self, "proc", second):
                other.start(self.config)
            other._launch.timeout = 0.02
            with patch.object(local.psutil, "net_connections", side_effect=stalled) as scan:
                try:
                    with patch.object(local.queue, "Queue", return_value=result):
                        with self.assertRaises(TimeoutError):
                            self.server.transport.request("POST", "/v1/jobs")
                    with patch.object(local.threading, "Thread") as thread:
                        for _ in range(3):
                            with self.assertRaises(TimeoutError):
                                other.transport.request("POST", "/v1/jobs")
                        thread.assert_not_called()
                    scan.assert_called_once_with(kind="tcp")
                    self.assertEqual(self.requests, [("GET", "/v1/health")] * 2)
                finally:
                    release.set()
                    self.assertTrue(finished.wait(2))
            self.server.verify()

    def test_scan_slot_released_on_start_failure_and_query_error(self):
        with self.server:
            self.server.start(self.config)
            with patch.object(local.threading.Thread, "start", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    self.server.verify()
            with patch.object(local.psutil, "net_connections", side_effect=OSError):
                with self.assertRaises(RuntimeError):
                    self.server.verify()
            self.server.verify()

    def test_changed_listener_blocks_writes(self):
        with self.server:
            self.server.start(self.config)
            self.listener.laddr.ip = "0.0.0.0"
            with self.assertRaises(RuntimeError):
                self.server.transport.request("POST", "/v1/jobs")
            self.listener.laddr.ip = "127.0.0.1"
            self.listeners.append(self.listener)
            with self.assertRaises(RuntimeError):
                self.server.verify()
        self.assertEqual(len(self.requests), 1)
        self.no_signals()

    def test_bad_ready_never_connects(self):
        for key, value in (("generation", True), ("device", "cuda"), ("session_id", "e" * 32),
                           ("versions_sha256", None), ("versions_sha256", "z" * 64),
                           ("plan_sha256", "bad"), ("port", 65536), ("token", "extra")):
            with self.subTest(key=key, value=value):
                data = dict(self.ready, **{key: value})
                if value is None:
                    del data[key]
                self.raw = json.dumps(data).encode() + b"\n"
                with self.assertRaises(RuntimeError):
                    local.LocalServer(Path("python")).start(self.config)
        self.transport.assert_not_called()
        self.no_signals()

    def test_health_must_match_journal(self):
        self.health["journal_id"] = "e" * 32
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.assertIsNone(self.server.transport)
        self.assertTrue(self.proc.stdin.closed)

    def test_bad_line_does_not_disclose_bootstrap(self):
        self.raw = b'{"pid":30,"pid":40,"error":"' + b"1" * 64 + b'"}\n'
        with self.assertRaises(RuntimeError) as caught:
            self.server.start(self.config)
        self.assertNotIn("1" * 64, str(caught.exception))
        self.assertTrue(self.proc.stdin.closed)
        self.transport.assert_not_called()

    def test_health_preserves_guard_refusal_only_after_clean_exit(self):
        for reason in (REASON_RESERVE, REASON_TELEMETRY):
            with self.subTest(reason=reason):
                server = local.LocalServer(Path("python"))
                refusal = LowRamRefusal(reason, "guard", {})
                # Manager preflight, bind, then the transport's health verifier.
                self.monitor.preflight.side_effect = [None, None, refusal]
                with self.assertRaises(LowRamRefusal) as caught:
                    server.start(self.config)
                self.assertIs(caught.exception, refusal)
                self.assertTrue(server.tree_empty)
                self.assertEqual(server.returncode, 0)
                self.assertIsNone(server.transport)
        self.assertEqual(self.requests, [])

    def test_health_refusal_cannot_hide_unknown_exit(self):
        refusal = LowRamRefusal(REASON_RESERVE, "guard", {})
        self.monitor.preflight.side_effect = [None, None, None, refusal]
        self.proc.wait.side_effect = subprocess.TimeoutExpired("python", 1)
        with self.assertRaises(TimeoutError), self.server:
            self.server.start(self.config)
        self.proc.wait.assert_called_once()
        self.assertFalse(self.server.tree_empty)
        self.assertEqual(self.requests, [])

    def test_health_refusal_cannot_hide_failed_server_cleanup(self):
        refusal = LowRamRefusal(REASON_RESERVE, "guard", {})
        self.monitor.preflight.side_effect = [None, None, refusal]
        self.status = b"PID 30\nEMPTY\nEXIT 2\n"
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.start(self.config)
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIs(caught.exception.__context__, refusal)
        self.assertTrue(self.server.tree_empty)
        self.assertEqual(self.requests, [])

    def test_empty_stdout_after_snapshot_failure_is_not_a_pause(self):
        self.raw = b""
        self.status = b"PID 30\nEMPTY\nEXIT 2\n"
        with self.assertRaisesRegex(RuntimeError, "handshake failed"):
            self.server.start(self.config)
        self.assertTrue(self.server.tree_empty)
        self.assertEqual(self.server.returncode, 2)
        self.transport.assert_not_called()

    def test_refusal_requires_confirmed_empty_tree_and_server_exit_two(self):
        self.status = b"PID 30\nEMPTY\nEXIT 2\n"
        for code in ("memory", "low_ram", "cuda_unavailable"):
            with self.subTest(code=code):
                server = local.LocalServer(Path("python"))
                self.raw = json.dumps({"refused": code}).encode() + b"\n"
                with self.assertRaises(local.LocalResourceRefused) as caught:
                    server.start(self.config)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(str(caught.exception), code)
                self.assertTrue(server.tree_empty)
                self.assertEqual(server.returncode, 2)
                self.assertIsNone(server.transport)
        self.transport.assert_not_called()
        self.no_signals()

    def test_windows_refusal_waits_for_empty_job(self):
        local._WINDOWS = True
        self.proc.pid = 30
        self.raw = b'{"refused":"low_ram"}\n'
        self.proc.wait.return_value = self.api.GetExitCodeProcess.return_value = 2
        self.job.active.side_effect = [1, 0]
        with patch.object(local.time, "sleep"), self.assertRaises(local.LocalResourceRefused):
            self.server.start(self.config)
        self.assertEqual(self.job.active.call_count, 2)
        self.job.close.assert_called_once()
        self.assertTrue(self.server.tree_empty)
        self.transport.assert_not_called()

    def test_refusal_cannot_hide_unknown_tree_or_wrong_exit(self):
        self.raw = b'{"refused":"memory"}\n'
        for status, empty in ((b"", False), (b"EMPTY\n", True), (b"EMPTY\nEXIT 0\n", True),
                              (b"EMPTY\nEXIT -9\n", True), (b"EMPTY\nEXIT 1\n", True)):
            with self.subTest(status=status):
                self.status = b"PID 30\n" + status
                server = local.LocalServer(Path("python"))
                with self.assertRaises(RuntimeError) as caught:
                    server.start(self.config)
                self.assertNotIsInstance(caught.exception, local.LocalResourceRefused)
                self.assertEqual(server.tree_empty, empty)
        self.transport.assert_not_called()

    def test_refusal_timeout_is_not_retried_or_reclassified(self):
        self.raw = b'{"refused":"memory"}\n'
        self.status = b"PID 30\nEMPTY\nEXIT 2\n"
        self.proc.wait.side_effect = subprocess.TimeoutExpired("python", 1)
        with self.assertRaises(TimeoutError), self.server:
            self.server.start(self.config)
        self.proc.wait.assert_called_once()
        self.assertFalse(self.server.tree_empty)
        self.transport.assert_not_called()

    def test_refusal_rejects_free_text_extra_fields_and_extra_frames(self):
        self.status = b"PID 30\nEMPTY\nEXIT 2\n"
        for raw in (b'{"refused":"private"}\n', b'{"refused":1}\n',
                    b'{"refused":"memory","error":"private"}\n',
                    b'{"refused":"memory","refused":"low_ram"}\n',
                    b'{"refused":"memory"}\nprivate\n'):
            with self.subTest(raw=raw):
                self.raw = raw
                with self.assertRaises((ValueError, RuntimeError)) as caught:
                    local.LocalServer(Path("python")).start(self.config)
                self.assertNotIsInstance(caught.exception, local.LocalResourceRefused)
                self.assertNotIn("private", str(caught.exception))
        self.transport.assert_not_called()

    def test_linux_supervisor_loss_blocks_restart(self):
        self.status = b"PID 30\n"
        self.server.start(self.config)
        self.proc.poll.return_value = 0
        with self.assertRaises(RuntimeError):
            self.server.close()
        with self.assertRaises(RuntimeError):
            self.server.start(dict(self.config, generation=2))
        self.no_signals()

    def test_linux_abnormal_supervisor_exit_overrides_marker(self):
        self.server.start(self.config)
        self.proc.wait.return_value = -9
        with self.assertRaises(RuntimeError):
            self.server.close()
        self.no_signals()

    def test_linux_server_signal_and_empty_tree_are_independent(self):
        self.status = b"PID 30\nEMPTY\nEXIT -9\n"
        self.server.start(self.config)
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.close()
        self.assertEqual(caught.exception.returncode, -9)
        self.assertTrue(self.server.tree_empty)
        self.assertEqual(self.server.returncode, -9)
        self.server.close()
        self.proc.wait.assert_called_once()
        self.status = b"PID 30\nEMPTY\nEXIT 0\n"
        self.config["generation"] = self.ready["generation"] = self.health["generation"] = 2
        with self.server:
            self.server.start(self.config)
        self.assertEqual(self.server.returncode, 0)

    def test_empty_tree_without_valid_status_never_means_success(self):
        self.status = b"PID 30\nEMPTY\nEXIT 00\n"
        self.server.start(self.config)
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.close()
        self.assertIsNone(caught.exception.returncode)
        self.assertTrue(self.server.tree_empty)

    def test_start_error_survives_abnormal_server_exit(self):
        self.status = b"PID 30\nEMPTY\nEXIT 7\n"
        self.raw = b"not-json\n"
        with self.assertRaisesRegex(RuntimeError, "handshake failed") as caught:
            with self.server:
                self.server.start(self.config)
        self.assertEqual(self.server.returncode, 7)
        self.assertTrue(self.server.tree_empty)
        self.assertIn("server=7", caught.exception.__notes__[0])
        self.proc.wait.assert_called_once()

    def test_start_error_survives_one_bounded_cleanup_attempt(self):
        self.health["ready"] = False
        self.proc.wait.side_effect = subprocess.TimeoutExpired("python", 1)
        with self.assertRaisesRegex(RuntimeError, "identity not verified") as caught:
            with local.LocalServer(Path("python"), timeout=90) as server:
                server.start(self.config)
        self.assertFalse(server.tree_empty)
        self.assertIn("not confirmed", caught.exception.__notes__[0])
        self.proc.wait.assert_called_once()
        self.assertLessEqual(self.proc.wait.call_args.kwargs["timeout"], 5)

    def test_windows_direct_nonzero_exit(self):
        local._WINDOWS = True
        self.proc.pid = 30
        self.server.start(self.config)
        self.proc.wait.return_value = 4
        self.api.GetExitCodeProcess.return_value = 4
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.close()
        self.assertEqual(caught.exception.returncode, 4)
        self.assertTrue(self.server.tree_empty)
        self.job.close.assert_called_once()

    def test_windows_successful_launcher_does_not_hide_server_failure(self):
        self.launcher()
        self.server.start(self.config)
        self.api.GetExitCodeProcess.side_effect = lambda handle: 17 if handle == 140 else 0
        self.job.active.side_effect = [OSError(), 0]
        with self.assertRaises(OSError):
            self.server.close()
        self.assertFalse(self.server.tree_empty)
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.close()
        self.assertEqual(caught.exception.returncode, 17)
        self.assertEqual(caught.exception.launcher_returncode, 0)
        self.assertTrue(self.server.tree_empty)
        self.job.close.assert_called_once()

    def test_windows_launcher_failure_is_not_clean_exit(self):
        self.launcher()
        self.server.start(self.config)
        self.proc.wait.return_value = 8
        with self.assertRaises(local.LocalServerExit) as caught:
            self.server.close()
        self.assertEqual(caught.exception.returncode, 0)
        self.assertEqual(caught.exception.launcher_returncode, 8)
        self.assertTrue(self.server.tree_empty)

    def test_linux_unrelated_server_before_bootstrap(self):
        self.root.ppid.return_value = 90
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.transport.assert_not_called()
        self.no_signals()

    def test_linux_ready_cannot_substitute_supervisor_pid(self):
        self.ready["pid"] = 20
        with self.assertRaises(RuntimeError):
            self.server.start(self.config)
        self.transport.assert_not_called()
        self.no_signals()

    def test_transport_deadline_bounds_both_checks(self):
        with self.server:
            self.server.start(self.config)
            with patch.object(local.psutil, "net_connections") as scan:
                for sock in (None, self.sock):
                    with self.assertRaises(TimeoutError):
                        self.server.verify(sock, deadline=local.time.monotonic() - 1)
                scan.assert_not_called()

    def test_job_counts_late_worker_even_when_launcher_exited(self):
        self.launcher()
        self.server.start(self.config)
        self.proc.poll.return_value = 0
        self.job.active.side_effect = [1, 0]
        with patch.object(local.time, "sleep") as pause:
            self.server.close()
            pause.assert_called_once()
        self.assertEqual(self.job.active.call_count, 2)
        self.job.close.assert_called_once()
        self.no_signals()

    def test_job_accounting_failure_keeps_launch_blocked(self):
        self.launcher()
        self.server.start(self.config)
        self.job.active.side_effect = OSError
        with self.assertRaises(OSError):
            self.server.close()
        self.job.close.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.server.start(dict(self.config, generation=2))
        self.no_signals()

    def test_attach_failure_never_bootstraps_suspended_process(self):
        self.launcher()
        self.job.attach.side_effect = OSError
        with self.assertRaises(OSError):
            self.server.start(self.config)
        self.proc.terminate.assert_called_once()
        self.job.close.assert_called_once()
        self.transport.assert_not_called()

    def test_four_mib_includes_newline(self):
        config = dict(self.config, entries=[""])
        overhead = len(local.canonical(dict(token="0" * 64, config=config))) + 1
        config["entries"] = ["x" * (4 * 1024 * 1024 - overhead)]
        with self.server:
            self.server.start(config)
            self.assertEqual(len(self.proc.stdin.getvalue()), 4 * 1024 * 1024)
        config["entries"][0] += "x"
        with self.assertRaises(RuntimeError):
            self.server.start(dict(config, generation=2))
        self.popen.assert_called_once()

    def test_preflight_and_size_before_spawn(self):
        with self.assertRaises(RuntimeError):
            self.server.start(dict(self.config, entries=["x" * (4 * 1048576)]))
        self.monitor.preflight.side_effect = RuntimeError("low RAM")
        with self.assertRaisesRegex(RuntimeError, "low RAM"):
            self.server.start(self.config)
        self.popen.assert_not_called()

    def test_shutdown_timeout_blocks_restart(self):
        self.server.start(self.config)
        self.proc.wait.side_effect = subprocess.TimeoutExpired("python", 1)
        with self.assertRaises(TimeoutError):
            self.server.close()
        with self.assertRaises(RuntimeError):
            self.server.start(dict(self.config, generation=2))
        self.popen.assert_called_once()
        self.no_signals()


@unittest.skipUnless(sys.platform == "linux", "requires Linux child subreaper")
class LinuxSupervisorTests(unittest.TestCase):
    def test_setsid_orphan_keeps_supervisor_alive_until_eof(self):
        # The server exits immediately. Its child leaves the process group
        # and session, then reports only after adoption by the supervisor.
        worker = """
import os, signal, sys, time
if os.fork():
    os._exit(23)
signal.alarm(10)
os.setsid()
while os.getppid() != int(sys.argv[1]):
    time.sleep(0.01)
os.write(1, f'{os.getpid()} {os.getsid(0)} {os.getppid()}\\n'.encode())
os.read(0, 1)
os._exit(0)
"""
        runner = """
import os, runpy, sys
supervise = runpy.run_path(sys.argv[1])['supervise']
sys.exit(supervise([sys.executable, '-I', '-S', '-B', '-c', sys.argv[2], str(os.getpid())]))
"""
        script = Path(local.__file__).with_name("pod_supervisor.py")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-c", runner, str(script), worker],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, env={}, bufsize=0,
        )
        try:
            self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
            pid, session, parent = map(int, os.read(proc.stdout.fileno(), 128).split())
            self.assertEqual((session, parent), (pid, proc.pid))
            self.assertNotEqual(session, proc.pid)
            self.assertIsNone(proc.poll())
            with self.assertRaises(subprocess.TimeoutExpired):
                proc.wait(timeout=0.1)
        finally:
            # EOF releases the orphan even on assertion failure. Its own
            # alarm also bounds adoption failure independently of Manager.
            proc.stdin.close()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()  # only our still-unreaped direct test child
                proc.wait(timeout=2)
                raise
            finally:
                proc.stdout.close()
                proof = proc.stderr.read(128)
                proc.stderr.close()
        self.assertEqual(proc.returncode, 0)
        self.assertRegex(proof, rb"\APID [1-9][0-9]*\nEMPTY\nEXIT 23\n\Z")
