"""Disposable Linux/amd64 smoke test. No registry, rented worker or real inputs required."""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from manager.pod_client import Session
from manager.pod_preparation import LiveSearchEnvironment
from manager.pod_transport import Conflict, SSHTransport
from wdv3_server.bench import fixture
from wdv3_server.contract import PROTOCOL, Plan, digest, is_hex
from wdv3_server.manifest import LIMITS, Original
from wdv3_server.receipts import Challenge, Environment, Preparation, verify

SERVER = Path(__file__).resolve().parents[1] / "wdv3_server"
BASE = re.compile(r"(?:docker\.io/library/)?python@sha256:[a-f0-9]{64}")
SOCKET = "/var/run/docker.sock"
JOURNAL = "/state/work/jobs.sqlite"
CONFIG = "/run/secrets/pod.json"


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def run(*args, timeout=30):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, text=True)
    check(result.returncode == 0, f"{Path(args[0]).name} failed ({result.returncode})")
    return result.stdout.strip()


def docker(*args, timeout=30):
    return run("docker", "--host", "unix://" + SOCKET, *args, timeout=timeout)


def wheels(directory):
    """Resolve exactly one local file per pin. Keep unrelated files out of the build context."""
    records = {}
    for pin in (SERVER / "requirements-linux.txt").read_text().splitlines():
        name, version = pin.split("==")
        prefix = name.replace("-", "_") + "-" + version + "-"
        files = [p for p in directory.iterdir() if p.name.lower().startswith(prefix)
                 and re.fullmatch(r"[\w.-]+\.whl", p.name)]
        check(len(files) == 1 and files[0].is_file() and not files[0].is_symlink(), f"expected one wheel: {pin}")
        file = files[0]
        with file.open("rb") as stream:
            records[pin] = [file.name, hashlib.file_digest(stream, "sha256").hexdigest()]
    return records


def image_info(ref):
    info, = json.loads(docker("image", "inspect", ref))
    check((info["Os"], info["Architecture"]) == ("linux", "amd64"), "Linux amd64 image required")
    return info


def freeze(directory, lock):
    info = image_info("python:3.12-slim")
    refs = [ref for ref in info["RepoDigests"] or [] if BASE.fullmatch(ref)]
    check(len(refs) == 1, "need one verified Python RepoDigest")
    record = dict(base=refs[0], image_id=info["Id"], wheels=wheels(directory))
    with lock.open("x", encoding="utf-8") as file:
        json.dump(record, file, sort_keys=True, indent=2)


def build(directory, lock, work):
    pins = json.loads(lock.read_text("utf-8"))
    check(BASE.fullmatch(pins["base"]), "base must be a Python digest")
    check(image_info(pins["base"])["Id"] == pins["image_id"], "base identity mismatch")
    actual = wheels(directory)
    check(actual == pins["wheels"], "wheel lock mismatch")
    target = work / "wheels"
    target.mkdir()
    lines = []
    for pin, (name, sha) in actual.items():
        shutil.copyfile(directory / name, target / name)
        lines.append(f"{pin} --hash=sha256:{sha}\n")
    (target / "requirements.lock").write_text("".join(lines))
    iid = work / "iid"
    docker("build", "--builder", "default", "--network=none", "--pull=false", "--platform=linux/amd64",
           "--build-arg", "PYTHON_BASE=" + pins["base"], "--build-context", f"wheels={target}",
           "--iidfile", str(iid), str(SERVER), timeout=600)
    image = iid.read_text().strip()
    check(image_info(image)["Config"]["User"] == "10001:10001", "unexpected image user")
    print("base", pins["base"], "image", image, "lock", digest(pins))
    return image


@contextmanager
def tunnel(work):
    """Fresh, restricted, non-root OpenSSH service. No deployment keys or user config."""
    import pwd

    user = pwd.getpwuid(os.getuid()).pw_name
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for name in ("host", "client"):
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(work / name))
    key = " ".join((work / "host.pub").read_text().split()[:2])
    pin = work / "known_hosts"
    pin.write_text(f"[127.0.0.1]:{port} {key}\n")
    config = work / "sshd_config"
    config.write_text(f"""ListenAddress 127.0.0.1
Port {port}
HostKey {work}/host
PidFile {work}/sshd.pid
AuthorizedKeysFile {work}/client.pub
AllowUsers {user}
UsePAM no
PasswordAuthentication no
KbdInteractiveAuthentication no
AuthenticationMethods publickey
AllowTcpForwarding local
AllowStreamLocalForwarding no
AllowAgentForwarding no
PermitOpen 127.0.0.1:8189
MaxSessions 0
PermitTTY no
X11Forwarding no
""")
    cmd = ("/usr/sbin/sshd", "-f", str(config))
    run(*cmd, "-t")
    with subprocess.Popen([*cmd, "-D", "-e"], stdin=subprocess.DEVNULL) as service:
        try:
            yield SSHTransport("127.0.0.1", user, port, 8189, work / "client", pin, secrets.token_hex(32))
        finally:
            service.terminate()
            service.wait(timeout=5)


@contextmanager
def sandbox(image, work):
    volume = "wdv3-smoke-" + secrets.token_hex(12)
    config = work / volume
    config.mkdir(mode=0o755)
    config.chmod(0o755)
    docker("volume", "create", volume)
    try:
        flags = ("--pull=never", "--runtime=runc", "--read-only", "--security-opt=no-new-privileges",
                 "--cap-drop=ALL", "--memory=1536m", "--pids-limit=64", "--cgroupns=private",
                 "--mount", f"type=volume,src={volume},dst=/state,volume-nocopy",
                 "--mount", f"type=bind,src={config},dst=/run/secrets,readonly")
        # Only the bootstrap process can chown /state/work. It has no network or secrets.
        docker("run", "--rm", "--network=none", *flags, "--user=0:0", "--cap-add=CHOWN",
               "--entrypoint=python", image, "-c", """
import os, secrets
from pathlib import Path
marker = Path('/state/.wdv3-volume')
with marker.open('x') as out:
    out.write(secrets.token_hex(32))
marker.chmod(0o444)
os.mkdir('/state/work', 0o700)
os.chown('/state/work', 10001, 10001)
""")
        docker("run", "--rm", "--network=none", *flags, "--entrypoint=python", image, "-c", """
import os
from wdv3_server.runtime import available, check_space
assert os.geteuid() == os.getegid() == 10001
assert not os.path.exists('/var/run/docker.sock')
assert os.access('/state/work', os.W_OK) and not os.access('/run/secrets', os.W_OK)
assert 800 << 20 < available().ram <= 1536 << 20
check_space('/state/work', 1 << 20)
""")

        def cli(action, payload, serve=False):
            file = config / "pod.json"
            file.unlink(missing_ok=True)
            file.write_text(json.dumps(payload))
            file.chmod(0o444)  # parent of bind source is host-private (0700)
            mode = ("-d", "--network=host") if serve else ("--rm", "--network=none")
            return docker("run", *mode, *flags, image, action, CONFIG, JOURNAL)

        yield cli
    finally:
        docker("volume", "rm", volume)


def loopback_only():
    addresses = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        if not Path(table).exists():
            continue
        for line in Path(table).read_text().splitlines()[1:]:
            fields = line.split()
            address, port = fields[1].split(":")
            if fields[3] == "0A" and int(port, 16) == 8189:
                addresses.append(address)
    check(addresses == ["0100007F"], "API not exclusively on IPv4 loopback")


@contextmanager
def server(cli, action, payload, ssh):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 8189))
    container = cli(action, payload, serve=True)
    try:
        details, = json.loads(docker("inspect", container))
        check(details["HostConfig"]["NetworkMode"] == "host"
              and not details["HostConfig"]["PortBindings"]
              and not details["HostConfig"]["DeviceRequests"]
              and {m["Destination"] for m in details["Mounts"]} == {"/state", "/run/secrets"},
              "unexpected deployment")
        end = time.monotonic() + 15
        while True:
            try:
                health = ssh.request("GET", "/v1/health")
                break
            except OSError:
                check(time.monotonic() < end, "SSH health timeout")
                time.sleep(.15)
        loopback_only()
        plan = payload["plans"][0]
        check(health == dict(protocol=PROTOCOL, ready=True, generation=plan["generation"],
                             session_id=plan["session_id"], journal_id=payload["journal_id"]), "wrong session")
        yield
    finally:
        try:
            logs = subprocess.run(["docker", "--host", "unix://" + SOCKET, "logs", "--tail", "200", container],
                                  capture_output=True, timeout=10, check=True)
            for name in ("token", "mac_key"):
                if name in payload:
                    check(payload[name].encode() not in logs.stdout + logs.stderr, "secret in server log")
        finally:
            docker("rm", "-f", container)


def wait_state(ssh, job, expected):
    deadline = time.monotonic() + 15
    while True:
        row = ssh.request("GET", "/v1/jobs/" + job)
        if row["state"] == expected and (expected != "running" or 0 < row["completed"] < row["total"]):
            return row
        check(time.monotonic() < deadline and row["state"] in ("queued", "running", "cancel_requested"),
              "unexpected job state")
        time.sleep(.1)


def queue_smoke(cli, ssh):
    plans, grants = fixture()
    config = dict(plans=list(map(asdict, plans)), grants=grants, ssh_user=ssh.user,
                  host_pin=ssh.known_hosts.read_text().strip())
    jid = cli("init", config)
    check(is_hex(jid), "bad queue journal")
    config.update(token=ssh.token, journal_id=jid)
    session = Session(PROTOCOL, ssh.node, plans[0].session_id, 1, jid, "search", 10, 1, int(time.time()) + 60)

    def submit(plan, key):
        return ssh.request("POST", "/v1/jobs", json.dumps(plan.request(jid)).encode(), key)["job_id"]

    key = secrets.token_hex(16)
    with server(cli, "simulate", config, ssh):
        LiveSearchEnvironment(session, ssh).observe(ssh.node)
        job = submit(plans[0], key)
        check(submit(plans[0], key) == job, "idempotency failure")
        try:
            submit(plans[1], key)
        except Conflict:
            pass
        else:
            raise RuntimeError("key conflict accepted")
        check(wait_state(ssh, job, "completed")["completed"] == 16, "incomplete simulation")
        cancelled = submit(plans[1], secrets.token_hex(16))
        wait_state(ssh, cancelled, "running")
        ssh.request("POST", f"/v1/jobs/{cancelled}/cancel")
        wait_state(ssh, cancelled, "cancelled")
    with server(cli, "simulate", config, ssh):
        check(submit(plans[0], key) == job, "job changed after restart")
        check(ssh.request("GET", f"/v1/jobs/{job}/result")["result"] == {"simulated": True, "count": 16},
              "queue result mismatch")


def png():
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0\x10\x20\x30\xff")) + chunk(b"IEND", b""))


def prepare_smoke(cli, ssh):
    config = dict(ssh_user=ssh.user, host_pin=ssh.known_hosts.read_text().strip())
    probe = json.loads(cli("probe", config))
    env = Environment(**probe["environment"])
    check(env.node == ssh.node, "probe/transport mismatch")
    isolation = digest(["synthetic-container-check-only", env.commitment])
    challenge = Challenge(secrets.token_hex(16), env.node, probe["code_sha256"], probe["versions_sha256"],
                          isolation, env.commitment)
    raw = png()
    entry = Original(secrets.token_hex(16), hashlib.sha256(raw).hexdigest(), len(raw), "png", 1, 1)
    plan = Plan(PROTOCOL, secrets.token_hex(16), 1, "prepare", "unassigned", None,
                (entry.commitment,), (1,), digest("none"), LIMITS, challenge.commitment, digest("fixture"))
    spec = Preparation(plan, (entry,), challenge)
    grants = dict(protocol=PROTOCOL, session_id=plan.session_id, generation=1, role=plan.role, plans=[plan.sha256])
    config.update(isolated=True, isolation_sha256=isolation, challenge=asdict(challenge), grants=grants,
                  plans=[asdict(plan)], entries=[asdict(entry)], cdn_pins={})
    jid = cli("init-prepare", config)
    check(is_hex(jid), "bad prepare journal")
    key = secrets.token_bytes(32)
    config.update(token=ssh.token, journal_id=jid, mac_key=key.hex())
    with server(cli, "prepare", config, ssh):
        ssh.put(entry.ref, plan.sha256, entry.size, [raw], time.monotonic() + 10)
        job = ssh.request("POST", "/v1/jobs", json.dumps(plan.request(jid)).encode(), secrets.token_hex(16))["job_id"]
        wait_state(ssh, job, "completed")
        result = ssh.request("GET", f"/v1/jobs/{job}/result")
        check(result["job_id"] == job and result["plan_sha256"] == plan.sha256, "wrong prepare result")
        frame, = verify(spec, result["result"], key)["frames"]
        expected = hashlib.sha256(b"optimizer-rgba-v1\0" + struct.pack(">II", 1, 1) + b"\x10\x20\x30\xff")
        check(frame["pixel_sha256"] == expected.hexdigest(), "wrong RGBA identity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check"))
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("lock", type=Path)
    args = parser.parse_args()
    check(sys.platform == "linux" and os.getuid() != 0 and Path(SOCKET).is_socket(),
          "requires non-root Linux user with local Docker")
    check(not any(os.environ.get(k) for k in ("DOCKER_CONTEXT", "BUILDX_BUILDER", "BUILDKIT_HOST", "DOCKER_HOST")),
          "use local Docker default builder")
    if args.action == "freeze":
        freeze(args.wheelhouse, args.lock)
        return
    # OpenSSH StrictModes rejects ancestors writable by others (including /tmp).
    with tempfile.TemporaryDirectory(prefix=".wdv3-smoke-", dir=Path.home()) as tmp:
        work = Path(tmp)
        check(bool(re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(work))), "unsupported smoke directory")
        image = build(args.wheelhouse, args.lock, work)
        with tunnel(work) as ssh:
            for test in (queue_smoke, prepare_smoke):
                with sandbox(image, work) as cli:
                    test(cli, replace(ssh, token=secrets.token_hex(32)))
                print(test.__name__, "OK")


if __name__ == "__main__":
    main()
