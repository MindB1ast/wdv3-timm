"""Loopback only: ephemeral SSH keys, synthetic bundle and simulated GPU facts."""
import asyncio
import hashlib
import getpass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings
from unittest.mock import Mock, patch

try:
    import asyncssh
except ImportError:
    asyncssh = None

from .remote_package import CODE, LIMITS, canonical
from . import remote_cuda_control
from .remote_rental import Blocked, GPU, Rental
from .test_remote_rental import Fake, P
from manager.locking import locked
from .remote_ssh import HASH, HASH_SCRIPT, PROBE, SYNTHETIC, SYNTHETIC_SCRIPT, deliver, pinned_connection


class SupervisedInstall(unittest.TestCase):
    def test_supervised_install_limits_and_stop(self):
        from .remote_rental import digest
        provider = Fake()
        root = Path(self.enterContext(TemporaryDirectory()))
        rental = Rental(GPU(provider, prefix_matches=lambda x: x == "fixture"),
                        root/"synthetic.sqlite", lambda: 100)
        with locked(rental.path.with_suffix(".nonce.lock")):
            with patch("audit.remote_rental.os.getpid", return_value=999999):
                rental._watch_cycle("nonce")
            terms = rental.terms("create", P)
            rental.apply(terms, "create " + digest(terms))
            with patch("audit.remote_rental.os.getpid", return_value=999999):
                rental._watch_cycle("nonce")
            with self.assertRaisesRegex(Blocked, "traffic"), rental.guard():
                target = rental.destination("host", 22, "root")
                limits = rental.installation_limits(target, 100, 5)
                self.assertEqual(limits["prepare_deadline"], 110)
                rental.installation_limits(target, 100, 5, reserve=limits)
                with self.assertRaisesRegex(Blocked, "changed"):
                    rental.installation_limits(target, 100, 5, reserve=limits)
                with self.assertRaisesRegex(Blocked, "time"):
                    rental.installation_limits(target, 100, P.prepare_s)
                rental.installation_limits(target, P.upload_bytes, 5)
            self.assertEqual(rental.reconcile()["status"], "stopped")


@unittest.skipUnless(asyncssh, "requires optional asyncssh")
class LocalSSH(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        local = Path(tmp.name) / "bundle"
        self.remote = Path(tmp.name) / "server"
        self.remote.mkdir()
        files = {}
        frames = [dict(id=str(i)+".png") for i in range(4)]
        code = tuple(x for x in CODE if x.startswith("audit/"))
        self.enterContext(patch("audit.remote_ssh.CODE", code))
        for name in (["code/"+x for x in code] + ["inputs/"+x["id"] for x in frames]
                     + ["models/fake"]):
            data = b"fixture==1" if name.endswith(".lock") else b"synthetic"
            path = local/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        runtime = dict(platform="linux", python="3.11", cuda="12.6")
        raw = canonical(dict(schema="wdv3-remote-v1", kind="pilot", device="cuda",
                             frames=frames, files=files, limits=LIMITS, runtime=runtime))
        (local/"plan.json").write_bytes(raw)
        self.runtime = dict(**runtime, versions={"fixture": "1"}, arch="x86_64", device="cuda",
                            devices=1, gpu="fixture", ram_mib=16000, vram_mib=12000)
        self.bad_probe = False
        self.probes = []
        self.commands = []
        client = self.client = asyncssh.generate_private_key("ssh-ed25519")
        host = asyncssh.generate_private_key("ssh-ed25519")
        self.hosts = [asyncssh.generate_private_key("ssh-rsa"),
                      asyncssh.generate_private_key("ecdsa-sha2-nistp256"), host]
        connections = self.connections = []
        auth = self.auth = []

        class Server(asyncssh.SSHServer):
            def connection_made(self, conn):
                connections.append(conn)

            def begin_auth(self, username):
                auth.append(username)
                return True

            def public_key_auth_supported(self):
                return True

            def validate_public_key(self, username, key):
                return username == "fixture" and key == client.convert_to_public()

        server = await asyncssh.listen(
            "127.0.0.1", 0, server_factory=Server, server_host_keys=self.hosts,
            process_factory=self.process,
            sftp_factory=lambda chan: asyncssh.SFTPServer(chan, chroot=str(self.remote)))
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        self.args = dict(directory=local, plan_sha256=hashlib.sha256(raw).hexdigest(),
                         job={"fixture": True}, rental=Mock(),
                         host="127.0.0.1", port=server.get_port(), user="fixture",
                         key=client, fingerprint=host.get_fingerprint(), approve=lambda r: True)
        self.args["rental"].destination.return_value = dict(instance_id="n", generation=3, session="s")
        self.args["rental"].approved_gpu.return_value = "fixture"
        self.verify = self.enterContext(patch("audit.remote_package.verify_before_delivery",
                                              create=True, return_value=True))

    async def process(self, process):
        data = await process.stdin.read()
        self.commands.append((process.command, data))
        if process.command == "python3 -I -B -":
            process.stdout.write(self.reply)
            process.exit(self.status)
            return
        if hasattr(self, "recipe"):
            process_command = process.command.replace(self.recipe["python"], "python3", 1)
        else:
            process_command = process.command
        if process_command in (HASH, SYNTHETIC):
            script = HASH_SCRIPT if process_command == HASH else SYNTHETIC_SCRIPT
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-B", "-c", script, cwd=self.remote,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
            output, _ = await child.communicate(data.encode())
            result = json.loads(output)
            if process_command == SYNTHETIC and self.bad_probe:
                result = "wrong crop"
        elif process_command == PROBE:
            root = self.remote/json.loads(data)["root"]
            self.probes.append(((root/"code").exists(), (root/"inputs").exists()))
            matrix = [list(range(i, i+4)) for i in range(0, 16, 4)]
            value = sum(a*b for row in matrix for a, b in zip(row, reversed(row)))
            result = dict(self.runtime, synthetic=value)
        else:
            process.exit(1)
            return
        process.stdout.write(json.dumps(result))
        process.exit(0)

    def installation(self):
        recipe = "a"*64
        self.recipe = dict(recipe_sha256=recipe, python=f".wdv3-env/{recipe}/bin/python",
                           timeout_s=5, download_bytes=12345, sources=["fixture"])
        self.reply = json.dumps(dict(ready=True, reused=True, python=self.recipe["python"],
                                     recipe_sha256=recipe)) + "\n"
        self.status = 0
        module = Mock()
        module.plan.return_value = self.recipe
        module.script.return_value = "# synthetic installer\n"
        self.enterContext(patch("audit.remote_bootstrap", module, create=True))
        rental = self.args["rental"]
        rental.installation_limits.return_value = dict(prepare_deadline=100, upload_bytes=15000)
        rental.clock.return_value = 10
        self.args.update(approve_install=Mock(return_value=True))

    async def test_multi_host_algorithm_and_pin_before_auth(self):
        with patch.object(asyncssh, "connect", wraps=asyncssh.connect) as connect:
            async with pinned_connection(self.args, self.client) as conn:
                self.assertEqual(conn.get_server_host_key(), self.hosts[-1].convert_to_public())
        connect.assert_called_once()
        options = connect.call_args.kwargs
        self.assertIsNone(options["config"])
        self.assertIsNone(options["agent_path"])
        self.assertFalse(options["agent_forwarding"])
        self.assertIsNotNone(options["known_hosts"])
        self.assertEqual(options["server_host_key_algs"], ["ssh-ed25519"])
        verifier = options["client_factory"]().validate_host_public_key
        self.assertTrue(verifier(None, None, None, self.hosts[-1]))
        self.assertFalse(verifier(None, None, None, self.hosts[0]))
        for host in self.hosts[:2]:
            target = dict(self.args, fingerprint=host.get_fingerprint(),
                          host_key_algorithm=host.get_algorithm())
            async with pinned_connection(target, self.client) as conn:
                self.assertEqual(conn.get_server_host_key(), host.convert_to_public())
        self.assertEqual(len(self.connections), 3)
        self.assertEqual(self.auth, ["fixture"]*3)

    async def test_no_retry_with_other_advertised_key(self):
        # This is a genuine fingerprint on the same server, but for RSA, not Ed25519.
        self.args.update(fingerprint=self.hosts[0].get_fingerprint())
        with self.assertRaises(asyncssh.HostKeyNotVerifiable):
            await deliver(**self.args)
        self.assertEqual(len(self.connections), 1)
        self.assertFalse(self.auth)
        self.assertFalse(self.commands)
        with self.assertRaises(ValueError):
            pinned_connection(dict(self.args, host_key_algorithm="default"), self.client)
        self.assertEqual(len(self.connections), 1)

    async def test_encrypted_openssh_ed25519_loopback(self):
        try:
            import bcrypt
        except ImportError:
            self.skipTest("requires asyncssh[bcrypt]")
        self.assertTrue(callable(bcrypt.kdf))
        key = self.remote.parent / "dedicated-openssh"
        secret = "local-openssh-test-only"
        raw = self.client.export_private_key("openssh", passphrase=secret)
        self.assertTrue(raw.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----"))
        with self.assertRaises(asyncssh.KeyImportError):
            asyncssh.import_private_key(raw)
        key.write_bytes(raw)
        with patch.object(getpass, "getpass", return_value="wrong"), \
                self.assertRaisesRegex(PermissionError, "^secure SSH key unlock failed$"):
            pinned_connection(self.args, key, encrypted_key=True)
        with patch.object(getpass, "getpass", return_value=secret) as prompt:
            async with pinned_connection(self.args, key, encrypted_key=True) as conn, \
                    conn.start_sftp_client() as sftp:
                self.assertEqual(await sftp.realpath("."), "/")
        prompt.assert_called_once()
        self.assertEqual(self.auth, ["fixture"])
        self.assertEqual(len(self.connections), 1)
        self.assertFalse(self.commands)

    async def test_install_encrypted_key_and_selected_interpreter(self):
        self.installation()
        key = self.remote.parent / "dedicated"
        secret = "loopback-only-test-phrase"
        key.write_bytes(self.client.export_private_key("pkcs8-pem", passphrase=secret))
        self.args.update(key=key, encrypted_key=True)
        with patch.object(getpass, "getpass", return_value="wrong"), \
                self.assertRaisesRegex(PermissionError, "^secure SSH key unlock failed$"):
            await deliver(**self.args)
        with patch.object(getpass, "getpass", side_effect=lambda _: warnings.warn(
                "fallback", getpass.GetPassWarning)), self.assertRaises(PermissionError):
            await deliver(**self.args)
        self.assertFalse(self.commands)
        with patch.object(getpass, "getpass", return_value=secret) as prompt:
            receipt = await deliver(**self.args)
        prompt.assert_called_once()
        self.assertEqual(self.commands[0], ("python3 -I -B -", "# synthetic installer\n"))
        self.assertTrue(all(c.startswith(self.recipe["python"]+" -I -B ") for c, _ in self.commands[1:]))
        self.assertEqual(self.probes, [(True, False)])
        self.assertTrue(receipt["installation"]["reused"])
        terms, = self.args["approve_install"].call_args.args
        self.assertEqual(terms["bootstrap"], self.recipe)
        self.assertEqual(terms["phase"], "install")
        self.assertEqual(terms["host_key_algorithm"], "ssh-ed25519")
        self.assertEqual(receipt["host_key_algorithm"], "ssh-ed25519")
        self.assertNotIn(secret, json.dumps([terms, self.commands, receipt]))
        receipt_file = self.remote.parent / "receipt.json"
        receipt_file.write_bytes(canonical(receipt))
        conn = Mock()
        conn.get_server_host_key.return_value.get_fingerprint.return_value = receipt["fingerprint"]
        with patch.object(remote_cuda_control, "binding_for", return_value={}), \
                patch.object(remote_cuda_control, "query",
                             side_effect=[receipt["runtime"], ConnectionError("preview")]) as query:
            with self.assertRaisesRegex(ConnectionError, "preview"):
                await remote_cuda_control.control(
                    conn, rental=self.args["rental"], directory=self.args["directory"], job={},
                    receipt_file=receipt_file, approval=receipt["approval_sha256"],
                    previous_journal=None, previous_plan=None, expires=100)
        self.assertEqual(query.await_count, 2)
        for call in query.await_args_list:
            self.assertTrue(call.args[1].startswith(self.recipe["python"]+" -I -B "))

    async def test_install_refusal_and_stale_plan(self):
        self.installation()
        consent = self.args["approve_install"]
        consent.return_value = False
        with self.assertRaises(PermissionError):
            await deliver(**self.args)
        consent.side_effect = lambda _: self.recipe.update(download_bytes=99999) or True
        with self.assertRaisesRegex(PermissionError, "terms changed"):
            await deliver(**self.args)
        self.args.update(fingerprint="SHA256:wrong")
        with self.assertRaises(asyncssh.HostKeyNotVerifiable):
            await deliver(**self.args)
        self.assertEqual(consent.call_count, 2)
        self.assertFalse(self.commands)

    async def test_install_rejects_bad_results_before_files(self):
        self.installation()
        for self.status, self.reply in [(1, self.reply), (0, self.reply*2), (0, "x"*1025),
                                       (0, self.reply.replace("bin/python", "bin/other")),
                                       (0, self.reply.replace("true", "1"))]:
            with self.assertRaises(ValueError):
                await deliver(**self.args)
        self.assertFalse(list(self.remote.iterdir()))
        self.assertFalse(self.probes)

    async def test_install_deadline_after_reply(self):
        self.installation()
        self.args["rental"].clock.return_value = 100
        with self.assertRaisesRegex(PermissionError, "expired"):
            await deliver(**self.args)
        self.assertEqual(len(self.commands), 1)
        self.assertFalse(list(self.remote.iterdir()))

    async def test_pin(self):
        self.args.update(fingerprint="SHA256:wrong")
        with self.assertRaises(asyncssh.HostKeyNotVerifiable):
            await deliver(**self.args)
        self.assertEqual(list(self.remote.iterdir()), [])

    async def test_wrong_gpu(self):
        self.args["rental"].approved_gpu.return_value = "rtx-3060-12gb"
        self.runtime["gpu"] = "NVIDIA GeForce RTX 3090"
        with self.assertRaisesRegex(ValueError, "GPU model"):
            await deliver(**self.args)
        self.assertFalse(list(self.remote.rglob("inputs")))
        self.assertFalse(list(self.remote.rglob("models")))

    async def test_synthetic_gate(self):
        self.bad_probe = True
        with self.assertRaisesRegex(ValueError, "synthetic"):
            await deliver(**self.args)
        self.assertEqual(self.probes, [(True, False)])
        self.assertFalse(list(self.remote.rglob("plan.json")))
        self.assertFalse(list(self.remote.rglob("models")))
        self.assertFalse(list(self.remote.rglob("inputs")))

    async def test_declined_data(self):
        self.args["approve"] = lambda t: t["phase"] == "code"
        with self.assertRaises(PermissionError):
            await deliver(**self.args)
        self.assertFalse(list(self.remote.rglob("models")))
        self.assertFalse(list(self.remote.rglob("inputs")))

    async def test_stale_snapshot_before_code(self):
        self.verify.side_effect = ValueError("search changed")
        with self.assertRaisesRegex(ValueError, "search changed"):
            await deliver(**self.args)
        self.assertFalse(list(self.remote.iterdir()))

    async def test_no_verifier_or_changed_generation(self):
        with patch("audit.remote_package.verify_before_delivery", None), self.assertRaises(PermissionError):
            await deliver(**self.args)
        self.args["rental"].destination.side_effect = [{"generation": 1}, {"generation": 2}]
        with self.assertRaises(PermissionError):
            await deliver(**self.args)
        self.assertFalse(list(self.remote.iterdir()))

    async def test_fourth_changed_before_code(self):
        (self.args["directory"]/"inputs/3.png").write_bytes(b"synthetiX")
        with self.assertRaisesRegex(ValueError, "changed"):
            await deliver(**self.args)
        self.assertFalse(list(self.remote.iterdir()))

    async def test_resume(self):
        first = await deliver(**self.args)
        self.assertEqual((first["instance_id"], first["generation"]), ("n", 3))
        self.assertNotIn("job", first)
        self.assertEqual(self.probes, [(True, False)])
        (self.remote/first["root"]/"models/fake").unlink()
        self.assertEqual((await deliver(**self.args))["sent"], ["models/fake"])
