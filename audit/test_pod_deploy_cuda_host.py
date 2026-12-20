"""Fictitious-inspect tests for the CUDA host profile. No Docker runs."""
import unittest

from . import pod_deploy_cuda_host as host

GPU = "GPU-12345678-9abc-def0-1234-56789abcdef0"
IMAGE = "a" * 64
MODELS = "/srv/wdv3-models"


def approved(role="tag", **over):
    config = dict(profile="linux-cuda-v1", role=role, image=IMAGE,
                  memory=2**31, gpu_uuid=GPU, models=MODELS)
    config.update(over)
    return config


def container(role="tag", **over):
    # Real inspect split: HostConfig.Mounts carries the requested specs
    # (Target/Source/ReadOnly/BindOptions/VolumeOptions); the top-level
    # Mounts are actual MountPoints (Destination/Source/RW/Name/Driver,
    # no BindOptions/VolumeOptions, Mode may be "" even when readonly).
    def bind_point(dest, rw, source):
        return dict(Destination=dest, RW=rw, Type="bind", Source=source, Mode="")

    def bind_spec(target, source, readonly):
        # Real Go omitempty serialisation: ReadOnly=false is omitted.
        spec = dict(Type="bind", Source=source, Target=target,
                    BindOptions=dict(NonRecursive=True))
        if readonly:
            spec["ReadOnly"] = True
        return spec

    doc = dict(
        Name=f"/wdv3-cuda-{role}",
        State=dict(Running=True, Paused=False, Restarting=False, Pid=42,
                   StartedAt="now"),
        HostConfig=dict(
            NetworkMode="host", CgroupnsMode="private", PidMode="",
            ReadonlyRootfs=True, Privileged=False, PortBindings={}, CapAdd=[],
            Devices=[], Runtime="runc", RestartPolicy={"Name": "no"},
            CapDrop=["ALL"], Memory=2**31, SecurityOpt=["no-new-privileges"],
            DeviceRequests=[dict(Driver="", Count=0, DeviceIDs=[GPU],
                                 Capabilities=[["gpu"]], Options=None)],
            Mounts=[
                dict(Type="volume", Source=host.volume_name(role),
                     Target="/state",
                     VolumeOptions=dict(NoCopy=True, Labels={}, Subpath="")),
                bind_spec("/control", host.CONTROL, False),
                bind_spec("/run/secrets", host.SECRETS, True),
                bind_spec("/models", MODELS, True)]),
        Config=dict(User="10001:10001", Image="sha256:" + IMAGE),
        Path="python", Args=["-m", "wdv3_server.lifecycle"],
        Image="sha256:" + IMAGE, Id="b" * 64,
        Mounts=[
            dict(Destination="/state", RW=True, Type="volume", Mode="",
                 Name=host.volume_name(role), Driver="local",
                 Source=f"/var/lib/docker/volumes/{host.volume_name(role)}/_data"),
            bind_point("/control", True, host.CONTROL),
            bind_point("/run/secrets", False, host.SECRETS),
            bind_point("/models", False, MODELS)])
    doc.update(over)
    return doc


def with_host(doc, **flags):
    changed = dict(doc)
    changed["HostConfig"] = dict(doc["HostConfig"], **flags)
    return changed


class CudaHostProfileTest(unittest.TestCase):
    def test_argv_is_fixed_and_gpu_pinned(self):
        for role in ("tag", "search"):
            with self.subTest(role=role):
                argv = host.build_argv(approved(role))
                self.assertEqual(argv[:3], ["/usr/bin/docker",
                                            "--host=unix:///var/run/docker.sock", "run"])
                self.assertIn("--pull=never", argv)
                self.assertIn("device=" + GPU, argv)
                self.assertNotIn("all", argv)
                self.assertIn(f"source={host.volume_name(role)},target=/state", " ".join(argv))
                self.assertIn(f"source={MODELS},target=/models,readonly", " ".join(argv))
                self.assertIn("--memory=" + str(2**31), argv)
                self.assertEqual(argv[argv.index("--entrypoint") + 1:],
                                 ["python", "sha256:" + IMAGE, "-m",
                                  "wdv3_server.lifecycle"])
                self.assertNotIn("device=all", " ".join(argv))
        nested = host.build_argv(approved(models="/srv/wdv3-models/sub"))
        self.assertIn("source=/srv/wdv3-models/sub,target=/models,readonly",
                      " ".join(nested))

    def test_approved_validation_negatives(self):
        bad = [
            dict(approved(), gpu_uuid="all"),
            dict(approved(), gpu_uuid=GPU.lower().replace("gpu-", "")),
            dict(approved(), gpu_uuid="GPU-1234-short"),
            dict(approved(), gpu_uuid=GPU + "-extra"),
            dict(approved(), image="tag:latest"),
            dict(approved(), image="A" * 64),
            dict(approved(), memory=0),
            dict(approved(), memory=True),
            dict(approved(), models="relative/models"),
            dict(approved(), models="/srv/../etc"),
            dict(approved(), models="/"),
            dict(approved(), models="/srv/wdv3-models/"),
            dict(approved(), models="/srv//wdv3-models"),
            dict(approved(), models="/srv/wdv3-models/../models"),
            dict(approved(), models="/srv/wdv3-models,evil"),
            dict(approved(), models='/srv/wdv3-models"evil'),
            dict(approved(), models="/srv/wdv3-models\tevil"),
            dict(approved(), models="/srv/wdv3-models\nevil"),
            dict(approved(), models="/etc/wdv3-models"),
            dict(approved(), models="/run/wdv3-secrets/models"),
            dict(approved(), models="/state/models"),
            dict(approved(), role="prepare"),
            dict(approved(), profile="linux-rootful-v1"),
            {k: v for k, v in approved().items() if k != "gpu_uuid"},
            dict(approved(), command="rm -rf /"),
        ]
        for config in bad:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    host.validate_approved(config)
                with self.assertRaises(ValueError):
                    host.build_argv(config)

    def test_evidence_positive_both_roles(self):
        for role in ("tag", "search"):
            with self.subTest(role=role):
                proof = host.evidence(container(role), (42, 10001, 10001),
                                      approved(role))
                self.assertEqual(proof["image_sha256"], IMAGE)
                self.assertEqual(proof["gpu_uuid"], GPU)
                self.assertEqual(proof["deployment_role"], role)
                self.assertNotIn("role", proof)  # runtime role is HMAC-confirmed
                self.assertEqual(proof["volume"], host.volume_name(role))
        # Options={} (other Docker versions) is the same empty map as the
        # real CLI's null; both are accepted, non-empty is not (below).
        doc = with_host(container("tag"), DeviceRequests=[dict(
            Driver="", Count=0, DeviceIDs=[GPU], Capabilities=[["gpu"]],
            Options={})])
        self.assertEqual(host.evidence(doc, (42, 10001, 10001),
                                       approved("tag"))["gpu_uuid"], GPU)

    def test_evidence_rejects_device_and_isolation_deviations(self):
        base = container()
        peer = (42, 10001, 10001)
        def req(**kw):
            entry = dict(Driver="", Count=0, DeviceIDs=[GPU],
                         Capabilities=[["gpu"]], Options={})
            entry.update(kw)
            return [entry]
        cases = [
            with_host(base, DeviceRequests=req(DeviceIDs=["all"], Count=-1)),
            with_host(base, DeviceRequests=req(Count=-1)),
            with_host(base, DeviceRequests=req(Count=True)),
            with_host(base, DeviceRequests=req(Count=1)),
            with_host(base, DeviceRequests=req(Driver="nvidia")),
            with_host(base, DeviceRequests=req(Options={"device": "x"})),
            with_host(base, DeviceRequests=req(DeviceIDs=[GPU, GPU])),
            with_host(base, DeviceRequests=req(DeviceIDs=["GPU-" + "0" * 36])),
            with_host(base, DeviceRequests=[]),
            with_host(base, DeviceRequests=req(Capabilities=[["compute"]])),
            with_host(base, DeviceRequests=req(Capabilities=[["gpu", "compute"]])),
            with_host(base, DeviceRequests=req(Capabilities=[["gpu"], ["model"]])),

            dict(base, Name="/wdv3-cuda-search"),
            dict(base, Name="wdv3-cuda-tag"),

            # Requested specs live in HostConfig.Mounts, not MountPoints.
            with_host(base, Mounts=[dict(s, BindOptions=dict(NonRecursive=False))
                                    if s["Target"] == "/models" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, BindOptions={})
                                    if s["Target"] == "/run/secrets" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, VolumeOptions=dict(NoCopy=False))
                                    if s["Target"] == "/state" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, VolumeOptions=dict(NoCopy=1))
                                    if s["Target"] == "/state" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, Source="/srv/other")
                                    if s["Target"] == "/models" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, Target="/state")
                                    if s["Target"] == "/models" else s
                                    for s in base["HostConfig"]["Mounts"]]),  # dup target
            # Cross-check spec vs actual: ReadOnly flipped in the spec.
            with_host(base, Mounts=[dict(s, ReadOnly=True)
                                    if s["Target"] == "/state" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            # omitempty boundary: explicit null/int is not "absent".
            with_host(base, Mounts=[dict(s, ReadOnly=None)
                                    if s["Target"] == "/state" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, ReadOnly=0)
                                    if s["Target"] == "/control" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, ReadOnly=None)
                                    if s["Target"] == "/control" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[{k: v for k, v in s.items() if k != "ReadOnly"}
                                    if s["Target"] == "/models" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            with_host(base, Mounts=[dict(s, ReadOnly=1)
                                    if s["Target"] == "/models" else s
                                    for s in base["HostConfig"]["Mounts"]]),
            dict(base, Mounts=[dict(m, Destination="/state")
                               if m["Destination"] == "/models" else m
                               for m in base["Mounts"]]),  # dup destination
            dict(base, Mounts=[dict(m, RW=0)
                               if m["Destination"] == "/models" else m
                               for m in base["Mounts"]]),  # RW not strict bool
            dict(base, Mounts=[dict(m, Source="/var/lib/docker/volumes/other/_data")
                               if m["Destination"] == "/state" else m
                               for m in base["Mounts"]]),
            with_host(base, Privileged=True),
            with_host(base, PortBindings={"8189/tcp": [{"HostPort": "8189"}]}),
            with_host(base, Memory=0),
            with_host(base, Runtime="nvidia"),
            with_host(base, SecurityOpt=[]),
            dict(base, Image="sha256:" + "c" * 64),
            dict(base, Args=["-m", "wdv3_server.cuda_service"]),
            dict(base, Mounts=base["Mounts"][:3] + [
                dict(Destination="/models", RW=True, Type="bind", Source=MODELS)]),
            dict(base, Mounts=base["Mounts"][:3] + [
                dict(Destination="/models", RW=False, Type="bind", Source="/srv/other")]),
            dict(base, Mounts=base["Mounts"][:3] + [
                dict(Destination="/models", RW=False, Type="volume", Name="models")]),
            dict(base, Mounts=[dict(m, Name="wdv3-state-search")
                               if m["Destination"] == "/state" else m
                               for m in base["Mounts"]]),  # wrong role volume
            dict(base, Mounts=base["Mounts"] + [dict(Destination="/extra", RW=True)]),
        ]
        for doc in cases:
            with self.subTest(doc=str(doc)[:80]):
                with self.assertRaises(ValueError):
                    host.evidence(doc, peer, approved("tag"))
        with self.assertRaises(ValueError):  # wrong peer pid
            host.evidence(base, (43, 10001, 10001), approved("tag"))
        with self.assertRaises(ValueError):  # wrong peer uid
            host.evidence(base, (42, 0, 0), approved("tag"))

    def test_volume_per_role(self):
        self.assertEqual(host.volume_name("tag"), "wdv3-state-tag")
        self.assertEqual(host.volume_name("search"), "wdv3-state-search")
        vol = dict(Name="wdv3-state-search", Driver="local", Options=None)
        self.assertIs(host.verify_volume(vol, "search"), vol)
        with self.assertRaises(ValueError):
            host.verify_volume(vol, "tag")
        with self.assertRaises(ValueError):
            host.verify_volume(dict(vol, Options={"o": "bind"}), "search")


if __name__ == "__main__":
    unittest.main()
