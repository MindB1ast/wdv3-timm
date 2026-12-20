"""Root-owned forced-command helper on the Linux host. No variable commands or paths."""
import hashlib
import hmac
import json
import os
import re
import stat
import time
import signal
import socket
import struct
import subprocess
import sys
from pathlib import Path

CONTROL = "/run/wdv3-control"
SECRETS = "/run/wdv3-secrets"
VOLUME = "wdv3-state"
TARGET = "wdv3-prepare"
LIMIT = 8192


def check(ok):
    if not ok:
        raise ValueError("unverified container")


def docker(*args):
    cmd = ["/usr/bin/docker", "--host=unix:///var/run/docker.sock", *args]
    result = subprocess.run(cmd, env={"PATH": "/usr/bin:/bin", "HOME": "/root"}, stdin=subprocess.DEVNULL,
                            capture_output=True, check=True, timeout=8)
    return result.stdout


def inspect():
    container, = json.loads(docker("container", "inspect", TARGET))
    return container


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def launch(request, mac):
    # This file and the single-use marker live in a root-only directory.
    root = Path("/etc/wdv3")
    approved = json.loads((root / "launch.json").read_bytes())
    config = json.loads((root / "series-template.json").read_bytes())
    key = bytes.fromhex(config["control_key"])
    check(len(key) == 32 and hmac.compare_digest(mac, hmac.digest(key, digest(request).encode(), "sha256").hex()))
    check(request["action"] == "deliver" and request["sequence"] == 0
          and request["launch"] == digest(approved) and approved["profile"] == "linux-rootful-v1"
          and approved["key"] == hashlib.sha256(key).hexdigest()
          and "binding" not in config and config["role"] == "prepare"
          and set(request["rental"]) == {"instance_id", "session", "generation", "deadline"}
          and digest(request["rental"]) == request["binding"]
          and config["deadline"] == request["deadline"] < request["rental"]["deadline"]
          and all(approved[k] == request[k] for k in
                  ("image", "memory", "node", "environment", "resources", "slots", "deadline")))
    image, memory = approved["image"], approved["memory"]
    check(re.fullmatch("[a-f0-9]{64}", image) and type(memory) is int and memory > 0)
    check(not any(Path(CONTROL).iterdir()) and not any(Path(SECRETS).iterdir()))
    volume, = json.loads(docker("volume", "inspect", VOLUME))
    check(volume["Driver"] == "local" and not volume["Options"] and volume["Name"] == VOLUME)
    check(time.time()+10 < request["expires"] <= min(request["deadline"], time.time()+55))
    (root / ("started-" + request["launch"])).touch(mode=0o600, exist_ok=False)
    install_config(dict(config, binding=request["rental"]))
    check(time.time()+8 < request["expires"])
    cid = docker("run", "--detach", "--pull=never", "--name", TARGET, "--network=host",
                 "--user=10001:10001", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                 "--runtime=runc", "--cgroupns=private", "--memory="+str(memory), "--restart=no",
                 "--mount", f"type=volume,source={VOLUME},target=/state,volume-nocopy",
                 "--mount", f"type=bind,source={SECRETS},target=/run/secrets,readonly,bind-recursive=disabled",
                 "--mount", f"type=bind,source={CONTROL},target=/control,bind-recursive=disabled",
                 "--entrypoint", "python", "sha256:"+image, "-m", "wdv3_server.lifecycle").decode().strip()
    check(re.fullmatch("[a-f0-9]{64}", cid))
    end = time.monotonic() + 10
    while time.monotonic() < end and time.time() < request["expires"]:
        if Path(CONTROL, "resident.sock").is_socket():
            obj = inspect()
            check(obj["Id"] == cid)
            try:
                listener(obj["State"]["Pid"])
                return cid
            except ValueError:
                pass
        time.sleep(.1)
    raise TimeoutError


def install_config(config):
    with Path(SECRETS, "series.json").open("xb") as out:
        os.fchmod(out.fileno(), 0o400)
        out.write(json.dumps(config, allow_nan=False).encode())
        out.flush()
        os.fsync(out.fileno())
        os.fchown(out.fileno(), 10001, 10001)


def listener(pid):
    status = Path(f"/proc/{pid}/status").read_text("ascii").splitlines()
    check(any(row.split() == ["NoNewPrivs:", "1"] for row in status))
    sockets = []
    for table in ("tcp", "tcp6"):
        for line in Path("/proc/net", table).read_text("ascii").splitlines()[1:]:
            row = line.split()
            addr, port = row[1].split(":")
            if row[3] == "0A" and int(port, 16) == 8189:
                check(addr == "0100007F")
                sockets.append(f"socket:[{row[9]}]")
    check(len(sockets) == 1)
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            if os.readlink(fd) == sockets[0]:
                return
        except FileNotFoundError:
            continue
    raise ValueError("wrong listener")


def evidence(container, peer, request):
    state, host = container["State"], container["HostConfig"]
    pid, uid, gid = peer
    check(state["Running"] is True and not state["Paused"] and not state["Restarting"]
          and pid == state["Pid"] > 1 and uid == gid == 10001)
    check(container["Config"]["User"] == "10001:10001" and container["Path"] == "python"
          and container["Args"] == ["-m", "wdv3_server.lifecycle"])
    check(host["NetworkMode"] == "host" and host["CgroupnsMode"] == "private"
          and host["PidMode"] in ("", "private") and host["ReadonlyRootfs"] is True
          and not host["Privileged"] and not host["PortBindings"] and not host["CapAdd"]
          and not host["Devices"] and not host["DeviceRequests"] and host["Runtime"] == "runc"
          and host["RestartPolicy"]["Name"] in ("no", "")
          and host["CapDrop"] == ["ALL"] and not host.get("Tmpfs")
          and host["SecurityOpt"] in (["no-new-privileges"], ["no-new-privileges:true"],
                                      ["no-new-privileges=true"])
          and not host.get("Init") and not host.get("VolumesFrom") and not host.get("GroupAdd")
          and not host.get("DeviceCgroupRules") and not host.get("PublishAllPorts"))
    mounts = container["Mounts"]
    check(len(mounts) == 3 and {m["Destination"]: m["RW"] for m in mounts}
          == {"/state": True, "/control": True, "/run/secrets": False})
    for m in mounts:
        if m["Destination"] == "/control":
            check(m["Type"] == "bind" and m["Source"] == CONTROL)
        if m["Destination"] == "/state":
            check(m["Type"] == "volume" and m["Name"] == VOLUME and m["Driver"] == "local")
        if m["Destination"] == "/run/secrets":
            check(m["Type"] == "bind" and m["Source"] == SECRETS)
    # .Image is the running container's immutable local image ID, not Config.Image (a tag).
    check(container["Image"] == "sha256:" + request["image"] and host["Memory"] == request["memory"] > 0)
    listener(pid)
    return dict(image_sha256=container["Image"][7:], memory=host["Memory"],
                container=container["Id"], pid=pid, started=state["StartedAt"])


def relay(line):
    check(len(line) <= LIMIT and line.endswith(b"\n"))
    request, mac = json.loads(line)
    check(request["role"] == "prepare")
    for path in (CONTROL, SECRETS):
        info = Path(path).lstat()
        check(stat.S_ISDIR(info.st_mode) and info.st_uid == info.st_gid == 10001
              and stat.S_IMODE(info.st_mode) == 0o700)
    cid = launch(request, mac) if "launch" in request else None
    check({p.name for p in Path(SECRETS).iterdir()} == {"series.json"})
    info = Path(SECRETS, "series.json").lstat()
    check(stat.S_ISREG(info.st_mode) and info.st_uid == 10001 and not info.st_mode & 0o077)
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(45)
        channel.connect(CONTROL + "/resident.sock")
        peer = struct.unpack("3i", channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        proof = evidence(inspect(), peer, request)
        check(cid is None or cid == proof["container"])
        channel.sendall(line)
        with channel.makefile("rb") as stream:
            reply = stream.readline(LIMIT + 1)
        check(reply.endswith(b"\n") and len(reply) <= LIMIT)
        check(evidence(inspect(), peer, request) == proof)
        proof["launched"] = cid is not None
        return json.dumps(proof, separators=(",", ":")).encode() + b"\n" + reply


if __name__ == "__main__":
    signal.alarm(55)
    try:
        check(os.geteuid() == 0 and len(sys.argv) == 1)
        sys.stdout.buffer.write(relay(sys.stdin.buffer.readline(LIMIT + 1)))
    except Exception:
        sys.exit(1)
