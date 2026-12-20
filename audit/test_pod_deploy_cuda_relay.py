"""Stubbed launch tests for the CUDA host relay. No Docker, SSH or GPU.

The trusted root files are real JSON in a temp directory; docker(),
inspect, listener and install_config are patched seams. The signed
request is built exactly as the operator adapter builds it
(lifecycle.signed over the wire fields), so a bad MAC, a wrong
launch pin or a replayed marker must refuse before any docker run.
"""
import hashlib
import hmac
import json
import os
import stat as statmod
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wdv3_server.contract import digest
from wdv3_server.lifecycle import signed
from wdv3_server.lifecycle_cuda import resources_pin as real_resources_pin
from . import pod_deploy_cuda_host as hostp
from . import pod_deploy_cuda_relay as relay

KEY = bytes.fromhex("c" * 64)
CID = "b" * 64


def approved(role="tag"):
    return dict(profile="linux-cuda-v1", role=role, image="a" * 64,
                memory=2**31, gpu_uuid="GPU-12345678-9abc-def0-1234-56789abcdef0",
                models="/srv/wdv3-models")


def template(role="tag"):
    deadline = int(time.time()) + 120
    plan = dict(protocol="pod-compute-v1", session_id="a" * 32, generation=1,
                role=role, partition="ordinary" if role == "tag" else "search",
                split_sha256=None if role == "tag" else "c" * 64,
                inputs=["d" * 64], ends=[1], profiles_sha256="e" * 64,
                limits_sha256="f" * 64, versions_sha256="1" * 64,
                vocabulary_sha256="2" * 64)
    limits = dict(image="a" * 64, node="3" * 64, environment="4" * 64,
                  host_sha256=digest(approved(role)), memory=2**31,
                  ram=2**30, vram=2**30, disk=2**30, max_entries=4,
                  max_bytes=2**30, untils=[deadline], search_inputs_sha256=None)
    return dict(profile="linux-cuda-v1", role=role,
                slots=[dict(plan=plan, journal_id="d" * 32)],
                limits=limits, control_key=KEY.hex(), deadline=deadline)


def stored_manifest(tmpl, appr):
    ids = [digest([digest(tmpl["slots"][0]["plan"]), "d" * 32])]
    return dict(profile="linux-cuda-v1", role=appr["role"], image=appr["image"],
                memory=appr["memory"], host=digest(appr),
                node=tmpl["limits"]["node"],
                environment=tmpl["limits"]["environment"],
                resources=real_resources_pin(appr["role"], tmpl["slots"],
                                             tmpl["limits"]),
                key=hashlib.sha256(KEY).hexdigest(), slots=digest(ids),
                deadline=tmpl["deadline"])


def image_record(appr):
    here = Path(relay.__file__).resolve().parent.parent / "wdv3_server"
    code = {name: hashlib.sha256((here / f"{name}.py").read_bytes()).hexdigest()
            for name in ("lifecycle", "lifecycle_cuda", "cuda_service")}
    return dict(image=appr["image"], code=code)


class CudaRelayLaunchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Narrow system stubs: POSIX uid/mode facts for the trusted root
        # directory and its JSON files, delegated to the real FS calls
        # for everything else. Overrides drive the negative cases.
        self.stat_overrides = {}
        self.dir_override = {}
        self._fd_paths = {}
        real_lstat, real_open, real_fstat = os.lstat, os.open, os.fstat

        def fake_lstat(path):
            p = Path(path)
            if p.name.startswith("etc"):
                ov = self.dir_override
                return SimpleNamespace(
                    st_mode=ov.get("st_mode", statmod.S_IFDIR | 0o700),
                    st_uid=ov.get("st_uid", 0), st_gid=ov.get("st_gid", 0))
            return real_lstat(path)

        def fake_open(path, flags=0, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            self._fd_paths[fd] = Path(path)
            return fd

        def fake_fstat(fd):
            p = self._fd_paths.get(fd)
            if p is None:
                return real_fstat(fd)
            if p.name == "series.json" and "series.json" not in self.stat_overrides:
                return SimpleNamespace(st_mode=statmod.S_IFREG | 0o400,
                                       st_uid=10001, st_gid=10001)
            ov = self.stat_overrides.get(p.name, {})
            return SimpleNamespace(
                st_mode=ov.get("st_mode", statmod.S_IFREG | 0o600),
                st_uid=ov.get("st_uid", 0), st_gid=ov.get("st_gid", 0))

        self.enterContext(patch.object(os, "lstat", fake_lstat))
        self.enterContext(patch.object(os, "open", fake_open))
        self.enterContext(patch.object(os, "fstat", fake_fstat))
        self.root = Path(self.tmp.name) / "etc"
        self.secrets = Path(self.tmp.name) / "secrets"
        self.control = Path(self.tmp.name) / "control"
        for path in (self.root, self.secrets, self.control):
            path.mkdir(parents=True)
        self.approved = approved()
        self.template = template()
        self.stored = stored_manifest(self.template, self.approved)
        (self.root / "cuda-approved.json").write_text(json.dumps(self.approved))
        (self.root / "cuda-series-template.json").write_text(
            json.dumps(self.template))
        (self.root / "cuda-launch.json").write_text(json.dumps(self.stored))
        (self.root / "cuda-image.json").write_text(
            json.dumps(image_record(self.approved)))
        self.rental = dict(instance_id="fixture", session="a" * 32,
                           generation=1, deadline=self.stored["deadline"] + 150)
        self.request = dict(
            profile="linux-cuda-v1", role="tag", action="deliver", sequence=0,
            nonce="5" * 32, binding=digest(self.rental),
            slots=self.stored["slots"], runtime=None,
            expires=time.time() + 40, until=0, deadline=self.stored["deadline"],
            image=self.stored["image"], memory=self.stored["memory"],
            resources=self.stored["resources"],
            environment=self.stored["environment"], node=self.stored["node"],
            ram=2**30, vram=2**30, disk=2**30, slot=None,
            launch=digest(self.stored), rental=self.rental)
        self.mac = hmac.digest(KEY, digest(self.request).encode(),
                                "sha256").hex()

    def fake_run(self, calls):
        volume = [dict(Name=hostp.volume_name("tag"), Driver="local",
                       Options=None)]

        def run(argv):
            calls.append(list(argv))
            if "volume" in argv:
                return json.dumps(volume).encode()
            return (CID + "\n").encode()

        return run

    def launch(self, request=None, mac=None):
        return relay.launch(request or self.request, mac or self.mac,
                            root=str(self.root), secrets=str(self.secrets),
                            control=str(self.control))

    def test_happy_launch_fixed_argv_and_single_use(self):
        calls, installed = [], []
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)), \
                patch.object(relay, "_inspect",
                             return_value=dict(Id=CID, State=dict(Pid=42))), \
                patch.object(relay, "listener", lambda pid: None), \
                patch.object(Path, "is_socket", return_value=True), \
                patch.object(relay, "install_config",
                             lambda config, secrets_dir=None: (
                                 installed.append(config),
                                 Path(secrets_dir, "series.json").write_bytes(b"{}"))):
            self.assertEqual(self.launch(), CID)
        self.assertEqual(installed, [dict(self.template, binding=self.rental)])
        run_argv = [c for c in calls if "run" in c]
        self.assertEqual(len(run_argv), 1)
        self.assertEqual(run_argv[0], hostp.build_argv(self.approved))
        self.assertTrue((self.root / ("started-" + digest(self.stored))).is_file())
        # Replay of the same signed launch refuses at the marker, no 2nd run.
        (self.secrets / "series.json").unlink()  # reach the marker check itself
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)), \
                patch.object(relay, "install_config", lambda **kw: None):
            with self.assertRaises(OSError):
                self.launch()
        self.assertEqual(len([c for c in calls if "run" in c]), 1)

    def test_bad_mac_wrong_launch_and_tamper_refuse_before_docker(self):
        calls = []
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
            with self.assertRaises(ValueError):  # bad MAC
                self.launch(mac="0" * 64)
            with self.assertRaises(ValueError):  # wrong launch pin
                self.launch(request=dict(self.request, launch="0" * 64),
                            mac=hmac.digest(
                                KEY, digest(dict(self.request,
                                                  launch="0" * 64)).encode(),
                                "sha256").hex())
        self.assertEqual(calls, [])
        # Tampered approved host object: stored host pin no longer matches.
        tampered = dict(self.approved, memory=2**30)
        (self.root / "cuda-approved.json").write_text(json.dumps(tampered))
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
            with self.assertRaises(ValueError):
                self.launch()
        self.assertEqual(calls, [])

    def test_deliver_schema_and_limits_strict_before_docker(self):
        calls = []

        def signed_mac(request):
            return json.loads(signed(KEY, request))[1]

        mutations = [
            dict(ram=1), dict(ram=True), dict(vram=1), dict(disk="x"),
            dict(nonce="short"), dict(slot="a" * 32), dict(until=1),
            dict(sequence=True), dict(expires="soon"),
            dict(memory=2147483648.0),  # float is not the int pin
            dict(rental=dict(self.rental, instance_id="bad id!")),
            dict(rental=dict(self.rental, instance_id="x" * 65)),
            dict(rental=dict(self.rental, instance_id="")),
            dict(extra="field"),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                request = dict(self.request, **mutation)
                if "rental" in mutation:  # binding+MAC follow the rental
                    request["binding"] = digest(request["rental"])
                if "extra" in mutation:
                    request["surprise"] = 1
                with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
                    with self.assertRaises(ValueError):
                        self.launch(request=request, mac=signed_mac(request))
        self.assertEqual(calls, [])
        # Limits tampering in the trusted template refuses before Docker.
        for name, mutate in (
                ("ram over memory", lambda lim: lim.update(ram=2**32)),
                ("max_bytes over reserve", lambda lim: lim.update(max_bytes=2**31)),
                ("untils not series deadline", lambda lim: lim.update(untils=[100])),
                ("search pin on tag", lambda lim: lim.update(
                    search_inputs_sha256="a" * 64))):
            with self.subTest(limits=name):
                tmpl = json.loads((self.root / "cuda-series-template.json").read_text())
                mutate(tmpl["limits"])
                (self.root / "cuda-series-template.json").write_text(json.dumps(tmpl))
                with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
                    with self.assertRaises(ValueError):
                        self.launch()
                tmpl = json.loads((self.root / "cuda-series-template.json").read_text())
                mutate(tmpl["limits"])  # restore by rebuilding below
                (self.root / "cuda-series-template.json").write_text(
                    json.dumps(template()))
        self.assertEqual(calls, [])

    def test_relay_duplicate_keys_refused(self):
        line = b'[{"role":"tag","role":"search"}, "x"]\n'
        with self.assertRaises(ValueError):
            relay.relay(line, root=str(self.root), secrets=str(self.secrets),
                        control=str(self.control))

    def test_relay_exchange_listener_before_and_after(self):
        import io
        import stat as statmod
        import struct

        from .test_pod_deploy_cuda_host import container as host_container

        (self.secrets / "series.json").write_bytes(b"{}")
        reply = signed(KEY, {"role": "tag", "ok": True})

        class FakeSocket:
            sent = []

            def __init__(self, *args, **kwargs):
                pass

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def settimeout(self, value):
                pass

            def connect(self, path):
                self.path = path

            def getsockopt(self, level, optname, bufsize=0):
                return struct.pack("3i", 42, 10001, 10001)

            def sendall(self, data):
                FakeSocket.sent.append(data)

            def makefile(self, mode):
                return io.BytesIO(reply)

        def fake_lstat(self_path):
            if self_path.name == "series.json":
                return SimpleNamespace(st_mode=statmod.S_IFREG | 0o400,
                                       st_uid=10001, st_gid=10001)
            return SimpleNamespace(st_mode=statmod.S_IFDIR | 0o700,
                                   st_uid=10001, st_gid=10001)

        for action in ("warm", "close"):
            with self.subTest(action=action):
                listener_calls = []

                def fake_listener(pid):
                    listener_calls.append(pid)

                line = signed(KEY, {"role": "tag", "action": action})
                FakeSocket.sent = []
                with patch.object(relay.socket, "socket", FakeSocket), \
                        patch.object(relay.socket, "AF_UNIX", 1, create=True), \
                        patch.object(relay.socket, "SO_PEERCRED", 17, create=True), \
                        patch.object(relay, "_inspect",
                                     return_value=host_container("tag")), \
                        patch.object(relay, "listener", fake_listener), \
                        patch.object(Path, "lstat", fake_lstat):
                    out = relay.relay(line, root=str(self.root),
                                      secrets=str(self.secrets),
                                      control=str(self.control))
                proof_line, reply_line = out.split(b"\n", 1)
                proof = json.loads(proof_line)
                self.assertEqual(proof["deployment_role"], "tag")
                self.assertIs(proof["launched"], False)
                self.assertEqual(reply_line, reply)
                self.assertEqual(FakeSocket.sent, [line])
                self.assertEqual(listener_calls, [42, 42])  # before and after

    def test_script_mode_import_resolves_sibling_modules(self):
        import os
        import shutil
        import subprocess
        import sys as _sys

        dest = Path(self.tmp.name) / "hostmods"
        dest.mkdir()
        here = Path(relay.__file__).resolve().parent
        for name in ("pod_deploy_cuda_relay.py", "pod_deploy_cuda_host.py",
                     "pod_deploy_host.py"):
            shutil.copy(here / name, dest / name)
        env = dict(os.environ, PYTHONPATH=str(dest))
        result = subprocess.run(
            [_sys.executable, "-c", "import pod_deploy_cuda_relay; print(pod_deploy_cuda_relay.PROFILE)"],
            cwd=str(dest), env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("linux-cuda-v1", result.stdout)
        # Isolated script mode (`python3 -IB <script>`, the forced
        # command form): -I drops script-dir/PYTHONPATH, the relay's
        # own bootstrap must still resolve its sibling modules, then
        # main() refuses cleanly (not root / EOF) with no traceback.
        isolated = subprocess.run(
            [_sys.executable, "-I", "-B", str(dest / "pod_deploy_cuda_relay.py")],
            cwd=str(self.tmp.name), env=dict(os.environ), stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=60)
        self.assertEqual(isolated.returncode, 1, isolated.stderr)
        self.assertEqual(isolated.stdout, "")
        self.assertNotIn("Traceback", isolated.stderr)

    def test_resources_recomputed_tamper_refuses_before_docker(self):
        def rewrite_template(mutate):
            tmpl = json.loads((self.root / "cuda-series-template.json").read_text())
            mutate(tmpl)
            (self.root / "cuda-series-template.json").write_text(json.dumps(tmpl))

        cases = [
            ("limits ram changed", lambda t: t["limits"].update(ram=2**30 + 1)),
            ("slot plan changed",
             lambda t: t["slots"][0]["plan"].update(vocabulary_sha256="9" * 64)),
        ]
        for name, mutate in cases:
            with self.subTest(case=name):
                calls = []
                rewrite_template(mutate)
                with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
                    with self.assertRaises(ValueError):
                        self.launch()
                self.assertEqual(calls, [])  # refused before Docker/marker
                self.assertEqual(list(self.root.glob("started-*")), [])
                (self.root / "cuda-series-template.json").write_text(
                    json.dumps(self.template))
        # Image code record tamper: recomputed resources no longer match.
        record = image_record(self.approved)
        record["code"]["lifecycle"] = "0" * 64
        (self.root / "cuda-image.json").write_text(json.dumps(record))
        calls = []
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
            with self.assertRaises(ValueError):
                self.launch()
        self.assertEqual(calls, [])

    def test_full_cudainference_fixture_launch_and_relay_exchange(self):
        import io
        import stat as statmod
        import struct
        from dataclasses import asdict as _asdict

        from wdv3_server.contract import PROTOCOL, Plan
        from wdv3_server.lifecycle_cuda import CudaInference
        from wdv3_server.manifest import LIMITS, Original, schedule

        from .test_pod_deploy_cuda_host import container as host_container

        root2 = Path(self.tmp.name) / "etc-full"
        root2.mkdir()
        entry = Original("a" * 32, hashlib.sha256(b"img").hexdigest(), 100,
                         "png", 10, 10)
        profile = dict(schema_version=1, name="ready",
                       tagger=dict(model="vit"),
                       full=dict(gen_threshold=.6, char_threshold=.7),
                       detectors=[])
        plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                    (entry.commitment,), schedule((entry,)),
                    digest([profile]), LIMITS, "1" * 64, "2" * 64)
        deadline = int(time.time()) + 120
        slot = dict(
            role="tag", plan=_asdict(plan), entries=[_asdict(entry)],
            profiles=[profile],
            grants=dict(protocol=PROTOCOL, session_id=plan.session_id,
                        generation=1, role="tag", plans=[plan.sha256]),
            directory=f"/state/{plan.sha256}/export",
            workspace=dict(ram=1 << 30, vram=1 << 30),
            settings=dict(device="cuda", wd_models={"vit": "/models/wd"},
                          yolo_models={}),
            cdn_pins={}, ssh_user="poduser",
            host_pin="host.example ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest",
            volume="/state", token="t" * 64, journal_id="d" * 32)
        limits = dict(image="a" * 64, node="3" * 64, environment="4" * 64,
                      host_sha256=digest(self.approved), memory=2**31,
                      ram=2**30, vram=2**30, disk=2**30, max_entries=4,
                      max_bytes=2**30, untils=[deadline],
                      search_inputs_sha256=None)
        tmpl = dict(profile="linux-cuda-v1", role="tag", slots=[slot],
                    limits=limits, control_key=KEY.hex(), deadline=deadline)
        rental = dict(instance_id="fixture", session="a" * 32, generation=1,
                      deadline=deadline + 150)
        backend = CudaInference(dict(tmpl, binding=rental))
        self.assertEqual(backend.plans, [plan])
        stored = stored_manifest(tmpl, self.approved)
        self.assertEqual(stored["resources"], backend.pin)
        (root2 / "cuda-approved.json").write_text(json.dumps(self.approved))
        (root2 / "cuda-series-template.json").write_text(json.dumps(tmpl))
        (root2 / "cuda-launch.json").write_text(json.dumps(stored))
        (root2 / "cuda-image.json").write_text(json.dumps(image_record(self.approved)))
        request = dict(
            profile="linux-cuda-v1", role="tag", action="deliver", sequence=0,
            nonce="5" * 32, binding=digest(rental), slots=stored["slots"],
            runtime=None, expires=time.time() + 40, until=0,
            deadline=stored["deadline"], image=stored["image"],
            memory=stored["memory"], resources=stored["resources"],
            environment=stored["environment"], node=stored["node"],
            ram=limits["ram"], vram=limits["vram"], disk=limits["disk"],
            slot=None, launch=digest(stored), rental=rental)
        calls = []
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)), \
                patch.object(relay, "_inspect",
                             return_value=dict(Id=CID, State=dict(Pid=42))), \
                patch.object(relay, "listener", lambda pid: None), \
                patch.object(Path, "is_socket", return_value=True), \
                patch.object(relay, "install_config",
                             lambda config, secrets_dir=None: Path(
                                 secrets_dir, "series.json").write_bytes(b"{}")):
            cid = relay.launch(request, hmac.digest(KEY, digest(request).encode(), "sha256").hex(),
                               root=str(root2), secrets=str(self.secrets),
                               control=str(self.control))
        self.assertEqual(cid, CID)
        # Positive relay exchange (warm) over the fake socket.
        (self.secrets / "series.json").write_bytes(b"{}")
        reply = signed(KEY, {"role": "tag", "ok": True})
        listener_calls = []

        class FakeSocket:
            sent = []

            def __init__(self, *args, **kwargs):
                pass

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def settimeout(self, value):
                pass

            def connect(self, path):
                pass

            def getsockopt(self, level, optname, bufsize=0):
                return struct.pack("3i", 42, 10001, 10001)

            def sendall(self, data):
                FakeSocket.sent.append(data)

            def makefile(self, mode):
                return io.BytesIO(reply)

        def fake_lstat(self_path):
            if self_path.name == "series.json":
                return SimpleNamespace(st_mode=statmod.S_IFREG | 0o400,
                                       st_uid=10001, st_gid=10001)
            return SimpleNamespace(st_mode=statmod.S_IFDIR | 0o700,
                                   st_uid=10001, st_gid=10001)

        line = signed(KEY, {"role": "tag", "action": "warm"})
        with patch.object(relay.socket, "socket", FakeSocket), \
                patch.object(relay.socket, "AF_UNIX", 1, create=True), \
                patch.object(relay.socket, "SO_PEERCRED", 17, create=True), \
                patch.object(relay, "_inspect", return_value=host_container("tag")), \
                patch.object(relay, "listener", lambda pid: listener_calls.append(pid)), \
                patch.object(Path, "lstat", fake_lstat):
            out = relay.relay(line, root=str(root2), secrets=str(self.secrets),
                              control=str(self.control))
        proof = json.loads(out.split(b"\n", 1)[0])
        self.assertEqual(proof["deployment_role"], "tag")
        self.assertEqual(listener_calls, [42, 42])

    def test_root_json_trust_checks_refuse_before_docker(self):
        cases = [
            ("dir mode 0750", "dir", dict(st_mode=statmod.S_IFDIR | 0o750)),
            ("dir uid 10001", "dir", dict(st_uid=10001)),
            ("dir gid 10001", "dir", dict(st_gid=10001)),
            ("file mode 0644", "cuda-approved.json",
             dict(st_mode=statmod.S_IFREG | 0o644)),
            ("file uid 10001", "cuda-series-template.json", dict(st_uid=10001)),
            ("file gid 10001", "cuda-launch.json", dict(st_gid=10001)),
            ("file symlink", "cuda-image.json",
             dict(st_mode=statmod.S_IFLNK | 0o400)),
        ]
        for name, target, override in cases:
            with self.subTest(case=name):
                if target == "dir":
                    self.dir_override = override
                else:
                    self.stat_overrides[target] = override
                calls = []
                with patch.object(relay, "_run", side_effect=self.fake_run(calls)):
                    with self.assertRaises(ValueError):
                        self.launch()
                self.assertEqual(calls, [])  # refused before Docker/marker
                self.dir_override = {}
                self.stat_overrides = {}

    def test_series_file_fd_checks_after_install_and_recheck(self):
        # Direct fd check: regular no-follow file, 10001:10001, exactly 0400.
        (self.secrets / "series.json").write_bytes(b"{}")
        relay._check_series_file(str(self.secrets))
        for name, override in (
                ("gid root", dict(st_gid=0)),
                ("uid root", dict(st_uid=0)),
                ("mode 0644", dict(st_mode=statmod.S_IFREG | 0o644)),
                ("symlink", dict(st_mode=statmod.S_IFLNK | 0o400))):
            with self.subTest(case=name):
                self.stat_overrides["series.json"] = override
                with self.assertRaises(ValueError):
                    relay._check_series_file(str(self.secrets))
                self.stat_overrides = {}
        # After-install gate in launch: a bad installed file refuses
        # before the docker run argv is ever issued.
        self.stat_overrides["series.json"] = dict(st_gid=0)
        calls = []

        def fake_install(config, secrets_dir=None):
            Path(secrets_dir, "series.json").write_bytes(b"{}")

        with patch.object(relay, "_run", side_effect=self.fake_run(calls)), \
                patch.object(relay, "install_config", fake_install):
            with self.assertRaises(ValueError):
                self.launch()
        self.assertEqual([c for c in calls if "run" in c], [])
        self.stat_overrides["series.json"] = dict(st_mode=statmod.S_IFREG | 0o644)
        with patch.object(relay, "_run", side_effect=self.fake_run(calls)), \
                patch.object(relay, "install_config", fake_install):
            with self.assertRaises(ValueError):
                self.launch()
        self.assertEqual([c for c in calls if "run" in c], [])

    def test_relay_rejects_wrong_deployment_role_before_socket(self):
        request = dict(self.request, role="search")
        line = signed(KEY, request)
        with self.assertRaises(ValueError):
            relay.relay(line, root=str(self.root), secrets=str(self.secrets),
                        control=str(self.control))


if __name__ == "__main__":
    unittest.main()
