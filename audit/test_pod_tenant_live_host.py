"""Offline only: no provider, key files, SSH or probe execution."""
import asyncio
import ast
import base64
import builtins
from contextlib import contextmanager, nullcontext
import hashlib
import json
import re
import symtable
from types import SimpleNamespace
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from . import pod_tenant_live_host as host


class LiveHost(unittest.TestCase):
    INSTANCE = "instance123"

    def setUp(self):
        self.args = SimpleNamespace(node=self.INSTANCE, offer="my3x3277m5", session="a"*32, ssh_key_id="dedicated",
                                    fingerprint="SHA256:" + "A"*43, key="private",
                                    volume="/workspace", host_key_algorithm="ssh-ed25519", cuda_smoke=False)
        plan = dict(offer_id=self.args.offer, template="linux", ssh_key_id="dedicated",
                    disk_bytes=10**9, upload_bytes=10**6, download_bytes=10**6,
                    prepare_s=300, work_s=60, export_s=30, stop_s=120, retain_s=60, budget_kop=200)
        self.state = dict(account="owner", generation=3, id=self.INSTANCE, session=self.args.session,
                          since=time.time(), deadline=time.time()+510, initial_cost=12, quote=dict(plan=plan))
        self.events = []

        @contextmanager
        def guard(*, expected, series_locks):
            self.assertEqual(expected, host.Rental._binding(self.state))
            self.events.append("guard")
            try:
                yield self.INSTANCE
            finally:
                self.events.append("stop")

        self.rental = Mock(spec=host.Rental)
        self.rental.locked.side_effect = self.rental._supervised.side_effect = lambda: nullcontext(self.state)
        self.rental.guard.side_effect = guard
        self.rental.own.return_value = dict(id=self.INSTANCE, ssh=dict(ready=True, host="example.invalid", port=22, user="tenant"))
        self.rental.destination.return_value = dict(instance_id=self.INSTANCE, generation=3,
                                                     session=self.args.session, deadline=self.state["deadline"])
        self.rental._stop_reason.return_value = None
        self.rental.installation_limits.return_value = dict(quote_sha256=host.digest(self.state["quote"]),
                                                            reserved_before=0, prepare_deadline=time.time()+300)
        self.enterContext(patch.object(host.ssh, "regular", return_value="checked-key"))
        self.connect = self.enterContext(patch.object(host.ssh, "pinned_connection"))
        self.billing = self.enterContext(patch.object(host, "stopped"))
        self.billing.side_effect = self.bill

    def bill(self, rental, snapshot):
        self.events.append("billing")
        self.assertEqual(host.Rental._binding(snapshot), host.Rental._binding(self.state))
        return dict(stopped=True, billing_verified=True, cost_kop=15, initial_cost=12)

    def test_pinned_one_shot(self):
        async def exchange(conn, cmd, check, report):
            check()
            self.events.append("probe")
            self.assertEqual(self.rental.installation_limits.call_args.kwargs["reserve"],
                             self.rental.installation_limits.return_value)
            self.assertEqual(report["upload_reserved"], len(cmd.encode()))

        with patch.object(host, "exchange", exchange):
            report = host.run(self.rental, self.args)
        self.assertTrue(report["success"])
        self.assertEqual(self.events, ["guard", "probe", "stop", "billing"])
        target, key = self.connect.call_args.args
        self.assertEqual((target["fingerprint"], key), (self.args.fingerprint, "checked-key"))
        for private in ("example.invalid", self.args.fingerprint, self.args.session, key):
            self.assertNotIn(private, json.dumps(report))

    def test_stale_session_never_claimed(self):
        self.args.session = "b"*32
        with self.assertRaises(ValueError):
            host.run(self.rental, self.args)
        self.rental.guard.assert_not_called()
        self.billing.assert_not_called()

    def test_wrong_offer_never_claimed(self):
        self.state["quote"]["plan"]["offer_id"] = "other"
        with self.assertRaises(ValueError):
            host.run(self.rental, self.args)
        self.rental.guard.assert_not_called()

    def test_offer_is_not_the_instance(self):
        self.args.node = self.args.offer
        with self.assertRaises(ValueError):
            host.run(self.rental, self.args)
        self.rental.guard.assert_not_called()

    def test_swapped_offer_and_instance(self):
        self.args.offer, self.args.node = self.args.node, self.args.offer
        with self.assertRaises(ValueError):
            host.run(self.rental, self.args)
        self.rental.guard.assert_not_called()
        self.connect.assert_not_called()

    def test_wrong_provider_instance(self):
        self.rental.own.return_value["id"] = "other"
        self.assertFalse(host.run(self.rental, self.args)["success"])
        self.connect.assert_not_called()
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_wrong_bound_instance(self):
        self.rental.destination.return_value["instance_id"] = "other"
        self.assertFalse(host.run(self.rental, self.args)["success"])
        self.connect.assert_not_called()
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_diagnostic_payload(self):
        cmd = host.command("tenant", "/workspace")
        encoded = re.search(r"b64decode\('([^']+)'\)", cmd).group(1)
        source = base64.b64decode(encoded, validate=True).decode()
        self.assertEqual(source, host.diagnostic_source("tenant", "/workspace"))
        tree = ast.parse(source)
        module = symtable.symtable(source, "<diagnostics>", "exec")
        known = set(dir(builtins)) | {s.get_name() for s in module.get_symbols()
                                      if s.is_imported() or s.is_assigned()}
        pending = [module]
        while pending:
            scope = pending.pop()
            pending.extend(scope.get_children())
            self.assertFalse({s.get_name() for s in scope.get_symbols()
                              if s.is_global() and s.is_referenced()} - known)
        funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual(set(funcs), {"require", "_ram", "directory", "cuda", "listen", "_linux"})
        fields = {kw.arg for node in ast.walk(funcs["_linux"]) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == "dict" for kw in node.keywords}
        self.assertEqual(fields | {"loopback_bind", "probe_sent"}, set(host.FLAGS + host.NUMBERS))

    def test_changed_destination(self):
        self.rental.destination.return_value["generation"] += 1
        self.assertFalse(host.run(self.rental, self.args)["success"])
        self.connect.assert_not_called()
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_insufficient_download(self):
        self.state["quote"]["plan"]["download_bytes"] = 1
        self.assertFalse(host.run(self.rental, self.args)["success"])
        self.connect.assert_not_called()
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def test_timeout_and_unverified_billing(self):
        self.billing.side_effect = TimeoutError("private")
        with patch.object(host, "exchange", side_effect=TimeoutError("private")):
            report = host.run(self.rental, self.args)
        self.assertFalse(report["success"] or report["billing_verified"])
        self.assertTrue(report["stop_or_billing_error"])
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(self.events, ["guard", "stop"])
        self.billing.assert_called_once()

    def test_challenge(self):
        token = b"x"*32
        conn, proc = MagicMock(), MagicMock()
        conn.create_process.return_value.__aenter__.return_value = proc
        data = dict.fromkeys(host.FLAGS, True) | dict.fromkeys(host.NUMBERS, 1)
        proc.stdout.readexactly = AsyncMock(return_value=hashlib.sha256(token).hexdigest().encode())
        proc.stdout.read = AsyncMock(side_effect=[json.dumps(data).encode(), b""])
        proc.stderr.read = AsyncMock(return_value=b"")
        proc.wait_closed = AsyncMock()
        proc.exit_status = 0
        reader = AsyncMock()
        reader.readexactly.return_value = token
        reader.read.return_value = b""
        conn.open_connection = AsyncMock(return_value=(reader, Mock()))
        report = {}
        asyncio.run(host.exchange(conn, "fixed", Mock(), report))
        self.assertTrue(report["ssh_direct_tcpip"])
        self.assertEqual(conn.open_connection.call_args.args, ("127.0.0.1", 8189))
        reader.readexactly.return_value = b"y"*32
        proc.stdout.read.side_effect = [json.dumps(data).encode(), b""]
        with self.assertRaises(ValueError):
            asyncio.run(host.exchange(conn, "fixed", Mock(), {}))
        with self.assertRaises(ValueError):
            host.summary(json.dumps(dict(data, uid="secret")).encode())

    def test_denied_forward_retains_only_safe_snapshot_and_fails(self):
        conn = MagicMock()
        self.connect.return_value.__aenter__.return_value = conn
        proc = MagicMock(exit_status=0)
        conn.create_process.return_value.__aenter__.return_value = proc
        conn.open_connection = AsyncMock(side_effect=OSError("private endpoint"))
        data = dict.fromkeys(host.FLAGS, True) | dict.fromkeys(host.NUMBERS, 1)
        data["probe_sent"] = False
        proc.stdout.readexactly = AsyncMock(return_value=b"a"*64)
        proc.stdout.read = AsyncMock(side_effect=[json.dumps(data).encode(), b""])
        proc.stderr.read = AsyncMock(return_value=b"")
        proc.wait_closed = AsyncMock()
        report = host.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertFalse(report["ssh_direct_tcpip"])
        self.assertEqual(report["diagnostics"], data)
        self.assertNotIn("private endpoint", json.dumps(report))
        self.assertEqual(self.events, ["guard", "stop", "billing"])

    def smoke_reply(self, **changes):
        self.args.cuda_smoke = True
        conn, proc = MagicMock(), MagicMock(exit_status=0)
        self.connect.return_value.__aenter__.return_value = conn
        conn.create_process.return_value.__aenter__.return_value = proc
        token = b"t"*32
        reader = AsyncMock()
        reader.readexactly.return_value = token
        reader.read.return_value = b""
        conn.open_connection = AsyncMock(return_value=(reader, Mock()))
        proc.stdout.readexactly = AsyncMock(return_value=hashlib.sha256(token).hexdigest().encode())
        data = dict.fromkeys(host.FLAGS + host.TOOLS, True) | dict.fromkeys(host.NUMBERS, 1)
        data.update(uid=0, gid=0, unprivileged=False)
        cuda = dict(torch_version="2.6.0+cu126", cuda_version="12.6", rtx3060=True,
                    vram_total=12 << 30, vram_free=10 << 30, synchronized=True, exact=True)
        cuda.update(changes)
        replies = [(json.dumps(data)+"\n").encode(), json.dumps(cuda).encode(), b""]
        self.assertLess(sum(map(len, replies)), host.REPLY)
        proc.stdout.read = AsyncMock(side_effect=replies)
        proc.stderr.read = AsyncMock(return_value=b"")
        proc.wait_closed = AsyncMock()
        return conn, proc

    def test_smoke_single_command(self):
        conn, _ = self.smoke_reply()
        report = host.run(self.rental, self.args)
        self.assertTrue(report["success"])
        self.assertFalse(report["linux_prepare_authorized"])
        self.assertNotIn("cuda_error", report)
        self.assertFalse(report["diagnostics"]["unprivileged"])
        conn.create_process.assert_called_once()
        size = len(conn.create_process.call_args.args[0].encode("ascii"))
        plan = self.state["quote"]["plan"]
        self.assertEqual(size, report["upload_reserved"])
        self.assertLessEqual(size, plan["upload_bytes"])
        self.assertLessEqual(report["download_limit"], plan["download_bytes"])
        self.assertEqual([call.args[2] for call in self.rental.installation_limits.call_args_list], [80]*3)
        self.assertEqual(self.events, ["guard", "stop", "billing"])
        source = host.diagnostic_source("tenant", "/workspace", True)
        ast.parse(source)
        ast.parse(host.CUDA_CHILD)
        self.assertIn("torch.cuda.synchronize", source)
        self.assertNotIn("import torch", host.diagnostic_source("tenant", "/workspace"))

    def test_smoke_fail_closed(self):
        for change, reason in ((dict(exact=False), "operation_failed"),
                               (dict(synchronized=False), "operation_failed"),
                               (dict(cuda_version=None, rtx3060=None), "cuda_failed"),
                               (dict(rtx3060=False), "gpu_mismatch"),
                               (dict(vram_free=99 << 30), "invalid_reply"),
                               (dict(torch_version="private endpoint"), "invalid_reply")):
            with self.subTest(change=change):
                self.smoke_reply(**change)
                report = host.run(self.rental, self.args)
                self.assertFalse(report["success"])
                self.assertEqual(report["cuda_error"], reason)
                self.assertTrue(report["diagnostics"]["useradd"])
                self.assertNotIn("private endpoint", json.dumps(report))
                self.assertTrue(report["billing_verified"])

    def test_child_timeout_preserves_host_snapshot(self):
        _, proc = self.smoke_reply()
        proc.stdout.read.side_effect = [next(proc.stdout.read.side_effect), TimeoutError()]
        report = host.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["diagnostics"]["uid"], 0)
        self.assertEqual(report["cuda_error"], "timeout")
        self.assertTrue(report["stopped"])

    def test_denied_smoke_forward_has_no_child_reply(self):
        conn, proc = self.smoke_reply()
        conn.open_connection.side_effect = OSError()
        data = json.loads(next(proc.stdout.read.side_effect))
        data["probe_sent"] = False
        proc.stdout.read.side_effect = [(json.dumps(data)+"\n").encode(), b""]
        report = host.run(self.rental, self.args)
        self.assertFalse(report["success"])
        self.assertEqual(report["diagnostics"], data)
        self.assertIsNone(report["cuda_smoke"])
        self.assertEqual(report["cuda_error"], "probe_not_sent")
        self.assertTrue(report["billing_verified"])

    def test_closed_child_errors(self):
        for reason in (*host.CHILD_ERRORS, "/private/path", "success"):
            with self.subTest(reason=reason):
                _, proc = self.smoke_reply()
                proc.stdout.read.side_effect = [next(proc.stdout.read.side_effect),
                                                json.dumps({"error": reason}).encode(), b""]
                report = host.run(self.rental, self.args)
                self.assertFalse(report["success"])
                self.assertEqual(report["cuda_error"], reason if reason in host.CHILD_ERRORS else "invalid_reply")
                self.assertNotIn("/private/path", json.dumps(report))
                self.assertTrue(report["diagnostics"]["probe_sent"])
                self.assertTrue(report["billing_verified"])

    def test_missing_first_report(self):
        for failure in (b"", TimeoutError("private"), OSError("private")):
            with self.subTest(failure=type(failure)):
                _, proc = self.smoke_reply()
                proc.stdout.read.side_effect = [failure]
                report = host.run(self.rental, self.args)
                self.assertFalse(report["success"])
                self.assertEqual(report["cuda_error"], "no_report")
                self.assertNotIn("private", json.dumps(report))
                self.assertTrue(report["billing_verified"])

    def test_interpreter_failures(self):
        with patch.object(host, "Path") as paths, patch("os.access", return_value=True), \
                patch("subprocess.Popen") as popen, patch("select.select") as select:
            path = paths.return_value.__truediv__.return_value
            path.is_file.return_value = False
            self.assertEqual(host._smoke(), {"error": "no_interpreter"})
            popen.assert_not_called()
            path.is_file.return_value = True
            path.resolve.return_value.stat.return_value.st_uid = 0
            path.resolve.return_value.stat.return_value.st_mode = 0o755
            child = popen.return_value.__enter__.return_value
            select.return_value = ([child.stdout], [], [])
            child.stdout.read.return_value = b""
            for code, reason in ((3, "torch_missing"), (4, "import_failed"), (0, "invalid_reply")):
                child.wait.return_value = code
                self.assertEqual(host._smoke(), {"error": reason})
            select.return_value = ([], [], [])
            self.assertEqual(host._smoke(), {"error": "timeout"})
            popen.side_effect = OSError("/private/path")
            self.assertEqual(host._smoke(), {"error": "interpreter_error"})
            popen.side_effect = None
            select.return_value = ([child.stdout], [], [])
            cpu = json.dumps(dict(torch_version="2.6.0+cpu", cuda_version=None, rtx3060=None,
                                  vram_total=None, vram_free=None, synchronized=False, exact=False)).encode()
            for codes in ([0, 4], [4, 0]):
                path.is_file.side_effect = iter([True, False, False, True] + [False]*14)
                child.wait.side_effect = codes
                child.stdout.read.side_effect = [cpu, b"", cpu, b""]
                self.assertEqual(host._smoke(), {"error": "import_failed"})
