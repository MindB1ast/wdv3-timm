"""Synthetic delivery through both operator steps; no SSH or system install."""

from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import shlex
import subprocess
from unittest.mock import patch

from audit import pod_tenant_delivery as delivery, pod_tenant_install as installer
from audit import pod_tenant_install_ssh as install_ssh
from audit.test_pod_tenant_delivery import DeliveryFixture
from audit.test_pod_tenant_transfer import _Peer
from manager.pod_transport import SSHTransport


class DeliveryInstallTests(DeliveryFixture):
    def setUp(self):
        super().setUp()
        hosts = self.base / "known_hosts"
        hosts.write_bytes(b"[owned]:2222 ssh-ed25519 AAAA\n")
        self.ssh = SSHTransport("owned", "operator", 2222, 8189, self.base / "key",
                                hosts, "never-forward-this-token")
        self.source = Path(delivery.__file__).read_bytes()
        self.receiver = sha256(self.source).hexdigest()
        self.slot = "/home/operator/new-slot"
        self.options = dict(self.approved, expected_node=self.ssh.node,
                            destination=self.slot, receiver_sha256=self.receiver)
        self.ack = delivery._encode([self.receiver, self.slot, self.plan]) + b"\n"
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))

    def deliver(self):
        return install_ssh.deliver(self.ssh, *self.inputs, max_bytes=delivery.LIMIT, **self.options)

    def test_confirmed_transfer_binds_install(self):
        upload = _Peer(self.ack)
        self.spawn.return_value = upload
        delivered = self.deliver()
        self.spawn.assert_called_once()
        upload_args, = self.spawn.call_args.args
        code = self.pins["standalone_sha256"]
        models = self.pins["models_sha256"]
        check = self.pins["check_sha256"]
        self.assertEqual(shlex.split(upload_args[-1])[-5:],
                         [self.slot, code, models, check, self.plan["manifest_sha256"]])
        self.assertEqual(upload.stdin.data, self.source + self.wire())
        self.assertEqual(upload.returncode, 0)
        self.assertEqual(delivered.receipt["delivery"], self.plan)
        self.assertEqual(delivered.receipt["receiver_sha256"], self.receiver)
        self.assertEqual(delivered.receipt["ack_bytes"], len(self.ack))

        # A different valid SSH identity with its own matching approval must
        # still fail against the original delivery, as must a sibling slot.
        other = replace(self.ssh, user="other")
        with self.assertRaises(ValueError):
            install_ssh.install(other, delivered, **dict(self.options, expected_node=other.node))
        for key in ("destination", "receiver_sha256", "expected_manifest_sha256", *self.pins):
            value = self.slot + "-other" if key == "destination" else "0" * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                install_ssh.install(self.ssh, delivered, **(self.options | {key: value}))
        self.spawn.assert_called_once()

        # Simulate the second SSH peer using the actual installer stdout
        # encoder. Derive the response pins from the request, not the fixture.
        def install_peer(args, **kwargs):
            slot, check_pin, code_pin, model_pin = shlex.split(args[-1])[-7:-3]
            result = dict(schema=installer.SCHEMA, ok=True, check_sha256=check_pin,
                          standalone_sha256=code_pin, models_sha256=model_pin,
                          python="3.11", cuda="12.6", runtime_checked=True, imports_checked=True)
            stdout = io.BytesIO()
            with patch.object(installer, "install", return_value=result), \
                    patch.object(installer, "os") as os:
                os.write.side_effect = lambda fd, data: stdout.write(data)
                status = installer.main([slot + "/root", check_pin, code_pin, model_pin, "30"])
            self.install_peer = _Peer(stdout.getvalue(), status)
            return self.install_peer

        self.spawn.side_effect = install_peer
        receipt = install_ssh.install(self.ssh, delivered, **self.options)
        self.assertEqual(receipt, dict(schema="pod-tenant-install-v1", ok=True, **self.pins,
                                       python="3.11", cuda="12.6", runtime_checked=True,
                                       imports_checked=True))
        install_args, = self.spawn.call_args.args
        self.assertEqual(install_args[-2], upload_args[-2])
        self.assertEqual(shlex.split(install_args[-1])[-7:-3], [self.slot, check, code, models])
        self.assertEqual(self.install_peer.stdin.data, b"1")
        self.assertEqual(self.install_peer.returncode, 0)
        with self.assertRaises(ValueError):
            install_ssh.install(self.ssh, delivered, **self.options)
        self.assertEqual(self.spawn.call_count, 2)

    def test_unconfirmed_transfer_cannot_authorize_install(self):
        wrong_slot = delivery._encode([self.receiver, self.slot + "-other", self.plan]) + b"\n"
        for ack, status in ((b"", 0), (self.ack[:-1], 0), (wrong_slot, 0),
                            (self.ack + b"x", 0), (self.ack, 255)):
            with self.subTest(ack=ack, status=status):
                self.spawn.reset_mock()
                upload = self.spawn.return_value = _Peer(ack, status)
                with self.assertRaisesRegex(RuntimeError, "^tenant transfer unconfirmed$"):
                    self.deliver()
                self.assertEqual(len(upload.stdin.data), len(self.source) + self.plan["wire_bytes"])
                for unconfirmed in (None, self.plan, json.loads(self.ack)):
                    with self.assertRaises(ValueError):
                        install_ssh.install(self.ssh, unconfirmed, **self.options)
                self.spawn.assert_called_once()
