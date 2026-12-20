"""Standalone tenant diagnostics. No provider, Manager, container engine or model imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import subprocess
import sys
import threading
import time

ADDRESS = ("127.0.0.1", 8189)
TTL = 20
UNKNOWN = None


def read_metric(path):
    with path.open("rb") as stream:
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise ValueError
    return raw.decode("ascii").strip()


def amount(text):
    if not re.fullmatch(r"[0-9]{1,20}", text):
        raise ValueError
    return int(text)


def cgroup(read=read_metric):
    """Report only the visible hierarchy. Never emit cgroup names or traverse host paths."""
    root = Path("/sys/fs/cgroup")
    try:
        membership = read(Path("/proc/self/cgroup"))
    except (OSError, ValueError):
        return {"layout": UNKNOWN}
    if membership != "0::/":
        return {"layout": "unsupported or non-root membership", "memory_headroom_bytes": UNKNOWN}

    def metric(name, *, maximum=False):
        try:
            text = read(root / name)
            return "max" if maximum and text == "max" else amount(text)
        except (OSError, ValueError):
            return UNKNOWN

    cap = metric("memory.max", maximum=True)
    used = metric("memory.current")
    headroom = max(0, cap - used) if type(cap) is int and used is not None else UNKNOWN
    cpu = UNKNOWN
    try:
        quota, period = read(root / "cpu.max").split()
        if amount(period) > 0:
            cpu = dict(quota_us="max" if quota == "max" else amount(quota), period_us=amount(period))
    except (OSError, ValueError):
        pass
    return dict(layout="visible v2 root", memory_max_bytes=cap, memory_current_bytes=used,
                memory_headroom_bytes=headroom, cpu=cpu, pids_max=metric("pids.max", maximum=True),
                pids_current=metric("pids.current"), ancestor_limits=UNKNOWN)


def directory(path):
    """Metadata only. No listing, write test, path resolution through symlinks or mount assumption."""
    try:
        for parent in (*reversed(path.parents), path):
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode):
                return {"directory": False}
        fs = os.statvfs(path)
        return dict(directory=True, uid=info.st_uid, gid=info.st_gid, mode=oct(stat.S_IMODE(info.st_mode)),
                    access_wx=os.access(path, os.W_OK | os.X_OK, effective_ids=True),
                    readonly=bool(fs.f_flag & os.ST_RDONLY), available_bytes=fs.f_bavail * fs.f_frsize,
                    actual_write=UNKNOWN, persistent=UNKNOWN)
    except FileNotFoundError:
        return {"directory": False}
    except (OSError, NotImplementedError):
        return {"directory": UNKNOWN}


def codecs():
    try:
        from PIL import features
        return {name: dict(supported=features.check(name), version=features.version(name))
                for name in ("jpg", "zlib", "webp")}
    except (ImportError, OSError, ValueError, AttributeError):
        return UNKNOWN


def cuda():
    """Passive indicators only: never open a device, load a driver or initialize CUDA."""
    def indicator(path, kind):
        try:
            return kind(Path(path).stat().st_mode)
        except FileNotFoundError:
            return False
        except OSError:
            return UNKNOWN

    return dict(control_node=indicator("/dev/nvidiactl", stat.S_ISCHR),
                device_zero=indicator("/dev/nvidia0", stat.S_ISCHR),
                driver_soname_x86_64=indicator("/usr/lib/x86_64-linux-gnu/libcuda.so.1", stat.S_ISREG),
                runtime_soname_cuda12=indicator("/usr/local/cuda/lib64/libcudart.so.12", stat.S_ISREG),
                usable=UNKNOWN, free_vram=UNKNOWN)


def snapshot():
    if sys.platform != "linux":
        raise ValueError("tenant requires Linux")
    return dict(scope="tenant", euid=os.geteuid(), egid=os.getegid(), cgroup=cgroup(),
                directories={name: directory(Path(name)) for name in ("/state", "/state/work", "/tmp")},
                pillow=codecs(), cuda=cuda(), loopback_bind=UNKNOWN, ssh_direct_tcpip=UNKNOWN,
                running_image_digest=UNKNOWN, linux_prepare_authorized=False)


def listen(report, emit, factory=socket.socket):
    """One bounded connection. Send only fresh random bytes, never accept a command."""
    bound = False
    try:
        with factory(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(ADDRESS)
            server.listen(1)
            bound = True
            token = secrets.token_bytes(32)
            end = time.monotonic() + TTL
            emit(dict(scope="challenge", sha256=hashlib.sha256(token).hexdigest(),
                      expires=int(time.time()) + TTL))
            server.settimeout(max(0, end - time.monotonic()))
            conn, peer = server.accept()
            with conn:
                if peer[0] != ADDRESS[0] or time.monotonic() >= end:
                    return dict(report, loopback_bind=True, probe_sent=False)
                conn.settimeout(min(1, end - time.monotonic()))
                conn.sendall(token)
            return dict(report, loopback_bind=True, probe_sent=True)
    except OSError:
        return dict(report, loopback_bind=bound, probe_sent=False)


def ssh_command(host, user, port, known_hosts):
    # SSH handles only a preverified public pin and an existing operator agent.
    # No key path, password, remote shell, multiplexing or local listener.
    if not (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", host)
            and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}", user)
            and 1 <= port <= 65535 and known_hosts.is_absolute()
            and re.fullmatch(r"(?:[A-Za-z]:)?/[A-Za-z0-9_./-]+", known_hosts.as_posix())):
        raise ValueError
    return ["ssh", "-F", "none", "-T", "-a", "-x", "-n", "-S", "none", "-oBatchMode=yes",
            "-oConnectTimeout=5", "-oConnectionAttempts=1", "-oPreferredAuthentications=publickey",
            "-oIdentityFile=none", "-oStrictHostKeyChecking=yes", "-oUpdateHostKeys=no",
            "-oVerifyHostKeyDNS=no", "-oGlobalKnownHostsFile=none", "-oHostKeyAlgorithms=ssh-ed25519",
            "-oUserKnownHostsFile=" + known_hosts.as_posix(), "-p", str(port),
            "-W", f"{ADDRESS[0]}:{ADDRESS[1]}", f"{user}@{host}"]


def via_ssh(command, timeout):
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            data = proc.stdout.read(33)
            if len(data) != 32 or proc.wait(timeout=timeout) != 0:
                return None
            return data
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def verify(host, user, port, known_hosts, sha256, expires, exchange=via_ssh):
    command = ssh_command(host, user, port, known_hosts)
    left = expires - time.time()
    if not re.fullmatch("[0-9a-f]{64}", sha256) or not 0 < left <= TTL:
        raise ValueError
    timeout = min(8, left)
    end = time.monotonic() + timeout
    try:
        data = exchange(command, timeout)
        ok = (time.time() < expires and time.monotonic() < end and type(data) is bytes and len(data) == 32
              and secrets.compare_digest(hashlib.sha256(data).hexdigest(), sha256))
    except (OSError, subprocess.SubprocessError):
        ok = False
    return dict(scope="operator", sha256=sha256, ssh_direct_tcpip=ok, running_image_digest=UNKNOWN,
                linux_prepare_authorized=False)


def emit(data):
    print(json.dumps(data, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("tenant").add_argument("--listen", action="store_true")
    ssh = commands.add_parser("ssh")
    for name in ("host", "user", "sha256"):
        ssh.add_argument("--" + name, required=True)
    ssh.add_argument("--port", type=int, required=True)
    ssh.add_argument("--known-hosts", type=Path, required=True)
    ssh.add_argument("--expires", type=int, required=True)
    args = vars(parser.parse_args())
    try:
        if args.pop("action") == "tenant":
            report = snapshot()
            if args["listen"]:
                report = listen(report, emit)
            emit(report)
            return int(args["listen"] and not report["probe_sent"])
        report = verify(**args)
        emit(report)
        return int(not report["ssh_direct_tcpip"])
    except (ValueError, OSError, OverflowError):
        parser.error("invalid or expired diagnostic input")


if __name__ == "__main__":
    sys.exit(main())
