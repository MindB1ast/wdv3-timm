"""Autonomous host profile for linux-cuda-v1 tag/search containers.

Sibling of ``audit.pod_deploy_host`` (the prepare profile, unchanged),
reduced to what can be decided without the neighbouring author's
private-wire contract: building the one fixed Docker argv from a
pre-approved host configuration, and verifying a collected
``docker container inspect`` document against it. This module never
runs Docker, never opens a socket and defines no launch/relay wire:
the Manager<->host request format, keys and timing belong to the
lifecycle neighbour's contract and are deliberately not invented
here. Nothing here is evidence of real placement -- ``evidence``
only checks an inspect document an operator hands it.

Host contract (all of it mandatory, mirroring prepare):
exactly one pre-approved full GPU UUID requested through
DeviceRequests (never "all", never a free-floating device), the
pinned local image ID, a hard memory limit, read-only rootfs with
all caps dropped and no-new-privileges, private cgroup namespace,
host networking with the app itself bound to loopback (no published
ports), a per-role state volume, read-only model delivery, and the
same secrets/control bind layout as prepare.
"""
import re
from pathlib import PurePosixPath

PROFILE = "linux-cuda-v1"
CONTROL = "/run/wdv3-control"
SECRETS = "/run/wdv3-secrets"
MODELS_TARGET = "/models"
# Dedicated models root: deliveries live at or below it, never at a
# service path (state/secrets/control) or anywhere else on the host.
MODELS_ROOT = "/srv/wdv3-models"
ROLES = ("tag", "search")
_GPU_RE = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_IMAGE_RE = re.compile(r"[a-f0-9]{64}")
_APPROVED_KEYS = {"profile", "role", "image", "memory", "gpu_uuid", "models"}


def check(ok):
    if not ok:
        raise ValueError("unverified cuda container")


def volume_name(role):
    """One state volume per role: tag and search never share /state."""
    check(role in ROLES)
    return f"wdv3-state-{role}"


def validate_approved(approved):
    """Operator-approved host configuration for exactly one container."""
    check(type(approved) is dict and set(approved) == _APPROVED_KEYS)
    check(approved["profile"] == PROFILE and approved["role"] in ROLES)
    check(type(approved["image"]) is str
          and _IMAGE_RE.fullmatch(approved["image"]) is not None)
    check(type(approved["memory"]) is int and approved["memory"] > 0)
    check(type(approved["gpu_uuid"]) is str
          and _GPU_RE.fullmatch(approved["gpu_uuid"]) is not None)
    models = approved["models"]
    # Mount-spec separators/quotes/control chars would change the
    # meaning of the argv mount string; reject them outright. The
    # path must be canonical (no //, trailing /, ./ or ../ forms --
    # PurePosixPath normalisation must be the identity) and must live
    # at or below the dedicated models root, which also excludes
    # "/", service paths (/state, secrets, control) and overlaps.
    check(type(models) is str and bool(models)
          and not any(c in models for c in ',"\'' + "\n\r\t")
          and all(31 < ord(c) != 127 for c in models))
    path = PurePosixPath(models)
    check(path.is_absolute() and str(path) == models
          and ".." not in path.parts and "." not in path.parts)
    root = PurePosixPath(MODELS_ROOT)
    check(path == root or root in path.parents)
    return approved


def build_argv(approved):
    """The single fixed ``docker run`` argv for this approved profile.

    No shell, no interpolation beyond the validated approved fields,
    no caller-supplied extra arguments: an agent cannot add flags,
    devices, mounts or commands through this builder.
    """
    validate_approved(approved)
    role = approved["role"]
    return [
        "/usr/bin/docker", "--host=unix:///var/run/docker.sock",
        "run", "--detach", "--pull=never",
        "--name", f"wdv3-cuda-{role}",
        "--network=host",
        "--user=10001:10001", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--runtime=runc", "--cgroupns=private",
        "--memory=" + str(approved["memory"]), "--restart=no",
        "--gpus", "device=" + approved["gpu_uuid"],
        "--mount", f"type=volume,source={volume_name(role)},target=/state,volume-nocopy",
        "--mount", f"type=bind,source={approved['models']},target={MODELS_TARGET},readonly,bind-recursive=disabled",
        "--mount", f"type=bind,source={SECRETS},target=/run/secrets,readonly,bind-recursive=disabled",
        "--mount", f"type=bind,source={CONTROL},target=/control,bind-recursive=disabled",
        "--entrypoint", "python", "sha256:" + approved["image"],
        "-m", "wdv3_server.lifecycle",
    ]


def verify_volume(volume, role):
    """A collected ``docker volume inspect`` entry for this role's volume."""
    check(type(volume) is dict)
    check(volume.get("Driver") == "local" and not volume.get("Options")
          and volume.get("Name") == volume_name(role))
    return volume


def _device_requests_ok(requests, gpu_uuid):
    """Exact DeviceRequests shape our ``--gpus device=<uuid>`` produces.

    Count must be the int ``0`` (bool is not int here; ``-1`` is
    Docker's "all", ``1`` would be a count request, not a device pin),
    Driver the empty default, DeviceIDs the single approved UUID,
    Capabilities exactly ``[["gpu"]]``. Options is the empty map: the
    real CLI leaves it unset, which inspect serialises as ``null``
    (a nil Go map); ``{}`` is the same empty map in other Docker
    versions. Both are accepted, any non-empty Options is not ours.
    """
    check(type(requests) is list and len(requests) == 1)
    request = requests[0]
    check(type(request) is dict)
    check(type(request.get("Count")) is int and request["Count"] == 0)
    check(request.get("Driver") == "")
    check(request.get("Options") in (None, {}))
    check(request.get("DeviceIDs") == [gpu_uuid])
    check(request.get("Capabilities") == [["gpu"]])


def _mounts_ok(container, host, approved):
    """Cross-check requested mounts (HostConfig) against actual MountPoints.

    Docker inspect carries the mount *specs* we requested in
    ``HostConfig.Mounts`` (Target/Source/ReadOnly plus BindOptions /
    VolumeOptions) and the resulting *actual* mounts in the top-level
    ``Mounts`` array (Destination/Source/RW/Name/Driver -- no
    BindOptions/VolumeOptions there). Both sets must exist, have
    unique targets, and agree with each other and with our argv:
    actual RW is a strict bool and the inverse of requested ReadOnly
    (``Mode`` in actual mounts may be empty even for readonly mounts,
    so it is never relied on). Requested ``ReadOnly`` follows Go
    omitempty serialisation: a false value may be absent entirely
    (accepted as false for the RW targets), while an explicit
    ``null``/int is never accepted; readonly targets must carry the
    explicit ``True``.
    """
    specs = host.get("Mounts")
    actual = container.get("Mounts")
    check(type(specs) is list and type(actual) is list
          and len(specs) == 4 and len(actual) == 4)
    by_target = {}
    for spec in specs:
        check(type(spec) is dict and type(spec.get("Target")) is str
              and spec["Target"].startswith("/"))
        check(spec["Target"] not in by_target)  # unique targets
        by_target[spec["Target"]] = spec
    by_dest = {}
    for point in actual:
        check(type(point) is dict and type(point.get("Destination")) is str)
        check(point["Destination"] not in by_dest)  # unique destinations
        by_dest[point["Destination"]] = point
    expected = {"/state": ("volume", volume_name(approved["role"]), False),
                "/control": ("bind", CONTROL, False),
                "/run/secrets": ("bind", SECRETS, True),
                MODELS_TARGET: ("bind", approved["models"], True)}
    check(set(by_target) == set(expected) and set(by_dest) == set(expected))
    for target, (kind, source, readonly) in expected.items():
        spec, point = by_target[target], by_dest[target]
        if readonly:  # explicit True required, omission/null/int refuse
            check(spec.get("ReadOnly") is True)
        else:  # omitempty: absent == false, explicit null/int refuse
            check("ReadOnly" not in spec or spec.get("ReadOnly") is False)
        check(spec.get("Type") == kind and spec.get("Source") == source)
        check(type(point.get("RW")) is bool and point["RW"] is not readonly
              and point.get("Type") == kind)
        if kind == "bind":
            check(point.get("Source") == source
                  and type(spec.get("BindOptions")) is dict
                  and spec["BindOptions"].get("NonRecursive") is True)
        else:
            options = spec.get("VolumeOptions")
            point_source = point.get("Source")
            check(point.get("Name") == source and point.get("Driver") == "local"
                  and type(options) is dict and options.get("NoCopy") is True
                  and type(point_source) is str
                  and PurePosixPath(point_source).is_absolute()
                  and point_source.endswith(f"/{source}/_data"))


def evidence(container, peer, approved):
    """Verify one collected inspect document + socket peer against approved.

    Pure check over the handed document (no /proc, no Docker call):
    the loopback-listener proof remains the runtime helper's job in
    the neighbouring wire contract, exactly as prepare's relay
    re-checks the listener around its exchange.
    """
    validate_approved(approved)
    check(type(container) is dict)
    state, host = container["State"], container["HostConfig"]
    pid, uid, gid = peer
    check(state["Running"] is True and not state["Paused"] and not state["Restarting"]
          and pid == state["Pid"] > 1 and uid == gid == 10001)
    check(container["Config"]["User"] == "10001:10001" and container["Path"] == "python"
          and container["Args"] == ["-m", "wdv3_server.lifecycle"]
          and container.get("Name") == f"/wdv3-cuda-{approved['role']}")
    check(host["NetworkMode"] == "host" and host["CgroupnsMode"] == "private"
          and host["PidMode"] in ("", "private") and host["ReadonlyRootfs"] is True
          and not host["Privileged"] and not host["PortBindings"] and not host["CapAdd"]
          and not host["Devices"] and host["Runtime"] == "runc"
          and host["RestartPolicy"]["Name"] in ("no", "")
          and host["CapDrop"] == ["ALL"] and not host.get("Tmpfs")
          and host["SecurityOpt"] in (["no-new-privileges"],
                                      ["no-new-privileges:true"],
                                      ["no-new-privileges=true"])
          and not host.get("Init") and not host.get("VolumesFrom")
          and not host.get("GroupAdd") and not host.get("DeviceCgroupRules")
          and not host.get("PublishAllPorts"))
    _device_requests_ok(host.get("DeviceRequests"), approved["gpu_uuid"])
    _mounts_ok(container, host, approved)
    # .Image is the running container's immutable local image ID.
    check(container["Image"] == "sha256:" + approved["image"]
          and host["Memory"] == approved["memory"] > 0)
    # deployment_role is this host profile's intent only; the runtime
    # role is confirmed by the HMAC-signed control protocol, not here.
    return dict(image_sha256=container["Image"][7:], memory=host["Memory"],
                container=container["Id"], pid=pid, started=state["StartedAt"],
                gpu_uuid=approved["gpu_uuid"],
                deployment_role=approved["role"],
                volume=volume_name(approved["role"]))
