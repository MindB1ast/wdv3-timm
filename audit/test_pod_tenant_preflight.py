"""Synthetic release, local journals, simulated SSH peers and controlled time."""
from copy import copy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import time
from unittest.mock import patch

from manager.optimizer_contract import validate_profile
from manager.pod_client import Session
from manager.pod_transport import SSHTransport
from wdv3_server.contract import digest
from wdv3_server.manifest import Original, RESERVE
from wdv3_server.receipts import Environment
from . import pod_tenant_attestation as attestation, pod_tenant_delivery as delivery
from . import pod_tenant_install_ssh as installer, pod_tenant_journal_ssh as remote
from . import pod_tenant_preflight as preflight
from .pod_deploy_tenant import TenantPython, launch_manifest
from .pod_session import Portion, Series
from .pod_tenant_preflight import observe
from .remote_rental import Blocked
from .test_pod_tenant_delivery import DeliveryFixture
from .test_pod_tenant_journals import fixture
from .test_pod_tenant_transfer import _Peer


class PreflightTests(DeliveryFixture):
    def install_peer(self, args, **kwargs):
        source = shlex.split(args[-1])[-8]
        seal, = re.findall(r"'([0-9a-f]{64} [0-9a-f]{64})'", source)
        receipt = dict(schema="pod-tenant-install-v1", ok=True, python="3.11", cuda="12.6",
                       runtime_checked=True, imports_checked=True, **self.pins)
        line = f"pod-tenant-install-v2 {seal} {digest('venv')}\n"
        return _Peer((json.dumps(receipt, sort_keys=True) + "\n" + line).encode("ascii"))

    def setUp(self):
        super().setUp()
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.env = Environment("operator", "gpu ssh-ed25519 AAAA", 8189, "b"*32, digest("volume"))
        self.ssh = SSHTransport("gpu", "operator", 22, 8189, self.base / "key",
                                self.base / "hosts", digest("token"))
        self.ssh.known_hosts.write_text(self.env.host_pin, encoding="ascii")
        receiver = sha256(Path(delivery.__file__).read_bytes()).hexdigest()
        destination = "/data/slot"
        root = destination + "/root"
        state = root + "/sessions/" + "4"*32
        volume = "/data"
        approval = dict(self.pins, receiver_sha256=receiver, expected_node=self.env.node,
                        destination=destination, expected_manifest_sha256=self.plan["manifest_sha256"])
        end = time.monotonic() + 120
        self.spawn.return_value = _Peer(delivery._encode([receiver, destination, self.plan]) + b"\n")
        with patch.object(attestation, "sealed_request_bound",
                          wraps=attestation.sealed_request_bound) as bound:
            delivered = preflight.deliver_v2(self.ssh, *self.inputs, deadline=end,
                                             expected_directory=state, volume=volume,
                                             max_bytes=delivery.LIMIT, **approval)
            bound.assert_called_once_with(root=root, state=state, volume=volume, node=self.env.node)
        self.spawn.side_effect = self.install_peer
        installed = remote.install_v2(self.ssh, delivered, deadline=end, **approval)

        profile = validate_profile(dict(schema_version=1, name="ready", detectors=[],
            tagger=dict(model="vit", labels_sha256="d"*64, weights_sha256="c"*64),
            full=dict(gen_threshold=.6, char_threshold=.7)))
        plans = tuple(replace(fixture(i), profiles_sha256=digest([profile]),
                              vocabulary_sha256="d"*64) for i in (1, 2))
        directory = self.base / "journals"
        prepared = remote.journals.prepare(directory, plans)
        until = int(time.time()) + 600
        self.binding = dict(instance_id="gpu-1", generation=1, session="f"*32, deadline=until + 10)
        slots, parts = [], []
        for i, ((plan, grants), jid) in enumerate(zip(remote.journals._slots(plans),
                                                      prepared.journal_ids, strict=True), 1):
            entry = Original(f"{i:032x}", digest(i), 10, "png", 1, 1)
            session = Session(plan.protocol, self.env.node, plan.session_id, plan.generation,
                              jid, "tag", 10, 1, until - (2-i)*300)
            parts.append(Portion(session, plan, f"{i+50:032x}"))
            slots.append(dict(plan=asdict(plan), grants=grants, journal_id=jid,
                              entries=[asdict(entry)], token=digest(["secret", i]), until=session.deadline))
        config = dict(directory=state, wd_models=root + "/models/wd", yolo_models=root + "/models/yolo",
                      device="cuda", profile=profile, workspace=dict(ram=100, vram=200),
                      max_bytes=1024, max_entries=2, deadline=until, slots=slots)
        code = self.pins["standalone_sha256"]
        launch = launch_manifest(root, code, self.env, config, parts, RESERVE + 100, 4096)
        self.tenant = TenantPython(root=root, installation_sha256=code, environment=self.env,
                                   config=config, manifest=launch)
        self.series = Series(digest("campaign"), tuple(parts), code, digest(config),
                             *attestation.budget(config), 40, 10, 4096, RESERVE + 100,
                             launch_sha256=digest(launch))
        publication = dict(expected_directory=state, expected_launch_sha256=digest(launch),
                           expected_journals_sha256=prepared.manifest_sha256,
                           expected_journal_ids=prepared.journal_ids, slot_refs=tuple(p.ref for p in parts))
        size = 88 * len(parts) + sum(r["bytes"] for r in json.loads(prepared.manifest)["files"].values())
        self.receipt = dict(schema="pod-tenant-journal-ssh-v2", directory=state, launch=digest(launch),
                            manifest_sha256=prepared.manifest_sha256, slots=len(parts), wire_bytes=size)
        self.spawn.side_effect = None
        self.spawn.return_value = _Peer(remote._READY_V2 + delivery._encode(self.receipt) + b"\n")
        confirmation = remote.send_v2(self.ssh, installed, directory, plans, config=config, launch=launch,
                                      deadline=end, max_bytes=2 << 20, **publication, **approval)
        self.assertEqual(self.spawn.call_count, 3)
        self.spawn.reset_mock()
        self.options = dict(**publication, approval=approval.copy(), confirmation=confirmation,
                            expected_binding_sha256=digest(self.binding), expected_wire_bytes=size,
                            expected_environment_sha256=self.env.commitment, uid=1001, volume=volume,
                            deadline=time.time() + 20)
        self.spawn.side_effect = self.observation_peer
        self.reply_changes = {}
        self.on_exchange = lambda request: None

    def observation_peer(self, args, **kwargs):
        peer = _Peer(b"")
        close = peer.stdin.close

        def respond():
            if peer.stdin.closed:
                return
            close()
            request = json.loads(peer.stdin.data)
            self.assertEqual(request["schema"], "pod-tenant-environment-v2")
            self.assertEqual(request["venv_sha256"], digest("venv"))
            reply = dict(request=digest(request), user="operator", uid=1001, boot_id=self.env.boot_id,
                         volume_id=self.env.volume_id, gpu="9"*32, total_vram=500, free_vram=200,
                         free_disk=4096, free_ram=RESERVE + 100, observed=time.time(),
                         venv_sha256=digest("venv"))
            peer.stdout.write(delivery._encode(reply | self.reply_changes) + b"\n")
            peer.stdout.seek(0)
            self.on_exchange(request)

        peer.stdin.close = respond
        return peer

    def check(self, **changes):
        return observe(self.tenant, self.series, self.binding, self.ssh, **(self.options | changes))

    def test_refused_before_delivery(self):
        state = self.options["expected_directory"]
        options = dict(self.options["approval"], expected_directory=state, volume=self.options["volume"],
                       deadline=time.monotonic() + 120, max_bytes=delivery.LIMIT)
        # Valid path components and a 1024-byte root, but a 4097-byte sealed request upper bound.
        volume = ("/" + "a"*229)*3 + "/" + "v"*32
        destination = volume + "/" + "s"*199 + "/" + "d"*95
        for change in (
            dict(expected_node=digest("other")), dict(volume="/dat"),
            dict(destination="/data/other"), dict(expected_directory="/data/slot/state"),
            dict(expected_directory=state.replace("/sessions/", "/extra/sessions/")),
            dict(expected_directory=state + "/extra"), dict(expected_directory=state[:-1]),
            dict(expected_directory=state[:-1] + "g"),
            dict(volume=volume, destination=destination,
                 expected_directory=destination + "/root/sessions/" + "4"*32),
        ):
            with self.subTest(change=change), patch.object(installer, "deliver") as deliver:
                with self.assertRaises(ValueError):
                    preflight.deliver_v2(self.ssh, *self.inputs, **(options | change))
                deliver.assert_not_called()
        self.spawn.assert_not_called()

    def test_only_fresh_observation(self):
        result = self.check()
        self.assertEqual(result["binding"], digest(self.binding))
        self.assertEqual(result["launch"], self.series.launch_sha256)
        self.assertEqual(result["environment"], self.env.commitment)
        self.assertEqual(result["venv_sha256"], digest("venv"))
        with self.assertRaises(ValueError):
            self.check(confirmation=result)
        with self.assertRaisesRegex(Blocked, "not verified"):
            self.tenant.check_launch(self.series)
        self.spawn.assert_called_once()

    def test_substitutions_refused_before_exchange(self):
        opts = self.options
        for key, value in (
            ("confirmation", self.receipt), ("confirmation", copy(opts["confirmation"])),
            ("expected_launch_sha256", digest("other")), ("expected_directory", "/data/other"),
            ("expected_journals_sha256", digest("other")), ("expected_wire_bytes", 1),
            ("expected_journal_ids", opts["expected_journal_ids"][::-1]),
            ("slot_refs", opts["slot_refs"][::-1]), ("expected_environment_sha256", digest("other")),
            ("deadline", time.time() - 1), ("deadline", time.time() + 90),
            ("approval", opts["approval"] | {"models_sha256": digest("other")}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(**{key: value})
        self.binding["generation"] += 1
        with self.assertRaises(ValueError):
            self.check()
        self.binding["generation"] -= 1
        self.tenant.environment = replace(self.env, boot_id="c"*32)
        with self.assertRaises(ValueError):
            self.check()
        self.tenant.environment = self.env
        # A self-consistent replacement launch still lacks the original journal ACK.
        original = self.series
        first, second = original.portions
        parts = (replace(first, ref=second.ref), replace(second, ref=first.ref))
        launch = launch_manifest(self.tenant.root, original.image_sha256, self.env,
                                 self.tenant._config, parts, original.ram_bytes, original.disk_bytes)
        self.tenant._manifest = launch
        self.series = replace(original, portions=parts, launch_sha256=digest(launch))
        with self.assertRaises(ValueError):
            self.check(slot_refs=opts["slot_refs"][::-1], expected_launch_sha256=digest(launch))
        self.series = original
        self.tenant._manifest = launch_manifest(self.tenant.root, original.image_sha256, self.env,
                                               self.tenant._config, original.portions,
                                               original.ram_bytes, original.disk_bytes)
        self.tenant._config["slots"][0]["token"] = digest("other")
        with self.assertRaises(ValueError):
            self.check()
        self.spawn.assert_not_called()

    def test_remote_mismatch_stops_at_observation(self):
        self.reply_changes["venv_sha256"] = digest("other")
        with self.assertRaises(ValueError):
            self.check()
        self.spawn.assert_called_once()
        self.assertIsNone(self.tenant._server)
        self.assertIsNone(self.tenant._series)

    def test_expiry_during_final_recheck(self):
        # Only the outer clock advances. The real attestation must succeed
        # before the final recheck; setup still has ten seconds in reserve.
        for axis in ("wall", "monotonic"):
            with self.subTest(axis=axis), patch.object(preflight, "time") as clock:
                now = time.time()
                clock.time.return_value = now
                clock.monotonic.return_value = 100.0

                def delay(request):
                    ttl = request["expires"] - request["issued"]
                    self.assertLess(request["expires"], now + 40)
                    if axis == "wall":
                        # The last check_current sees an unexpired setup lease.
                        clock.time.side_effect = [request["issued"], request["expires"]]
                    else:
                        clock.time.return_value = request["issued"]
                        clock.monotonic.return_value = 100.0 + ttl

                self.on_exchange = delay
                with self.assertRaises(ValueError):
                    self.check(deadline=now + 40)
        self.assertEqual(self.spawn.call_count, 2)

    def test_substitution_during_exchange(self):
        def change_binding(request):
            self.binding["generation"] += 1

        def change_approval(request):
            self.options["approval"]["receiver_sha256"] = digest("other")

        def change_tenant(request):
            self.tenant._index = 1

        for change in (change_binding, change_approval, change_tenant):
            with self.subTest(change=change.__name__):
                self.on_exchange = change
                with patch.dict(self.binding), patch.dict(self.options["approval"]), \
                        self.assertRaises(ValueError):
                    self.check()
                self.assertIsNone(self.tenant._server)
                self.assertIsNone(self.tenant._series)
        self.assertEqual(self.spawn.call_count, 3)
