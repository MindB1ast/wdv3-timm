"""Pod resource probes and operator-pinned prepare runtime."""
import hashlib
import os
import shutil
import sys
from pathlib import Path

from .contract import digest, require
from .manifest import MIB, Memory
from .receipts import Challenge, Environment

CODE = ("__init__", "__main__", "app", "contract", "delivery", "journal", "manifest",
        "prepare", "receipts", "runtime", "uploads")


def observe_environment(ssh_user, host_pin, volume):
    """The volume marker is created out of band by the operator, never by the pod."""
    require(sys.platform == "linux" and volume.is_absolute() and volume.resolve() == volume)
    require(volume.is_mount())
    marker = volume / ".wdv3-volume"
    require(marker.is_file() and not marker.is_symlink() and marker.stat().st_dev == volume.stat().st_dev)
    require(marker.stat().st_size <= 66 and marker.stat().st_mode & 0o222 == 0)
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text("ascii").strip().replace("-", "")
    return Environment(ssh_user, host_pin, 8189, boot_id, marker.read_text("ascii").strip())


def runtime_challenge(nonce, environment, isolation_sha256):
    from PIL import Image, features

    require(type(environment) is Environment)
    files = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
             for name in CODE}
    codecs = {name: features.version(name) for name in ("jpg", "zlib", "webp")}
    require(all(codecs.values()))
    versions = digest(dict(python=sys.version, pillow=Image.__version__, codecs=codecs))
    return Challenge(nonce, environment.node, digest(files), versions, isolation_sha256, environment.commitment)


def cgroup_available(host, root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Require a finite visible limit. Ancestors outside the mount are not observable."""
    import os
    import re
    import stat

    def check(ok):
        if not ok:
            raise ValueError("cgroup_invalid")

    def parts(path):
        check(path.startswith("/"))
        items = () if path == "/" else tuple(path[1:].split("/"))
        check(all(p and p.isprintable() and not p.endswith((" ", "."))
                  and "\\" not in p and ":" not in p for p in items))
        return items

    def number(text):
        check(re.fullmatch("[0-9]{1,20}", text) and int(text) < 1 << 64)
        return int(text)

    def read(path, mount=None):
        info = path.lstat()
        check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        # Unrelated mount names may contain arbitrary filesystem bytes.
        encoding = "utf-8" if path.name == "mountinfo" else "ascii"
        errors = "surrogateescape" if path.name == "mountinfo" else "strict"
        with path.open("r", encoding=encoding, errors=errors) as stream:
            check(os.path.samestat(info, os.fstat(stream.fileno())))
            if live and mount is not None:
                # st_dev alone cannot detect a bind of another group's counters.
                fd = stream.fileno()
                data = Path(f"/proc/self/fdinfo/{fd}").read_text("ascii")
                check(re.findall(r"^mnt_id:\s*([0-9]+)$", data, re.M) == [mount])
            value = stream.read(4194305)
            check(len(value) <= 4194304)
            return value

    def exists(path):
        try:
            path.lstat()
        except FileNotFoundError:
            return False
        return True

    def probe(free):
        check(type(free) is int and free >= 0)
        if live:
            check(os.readlink("/proc/self") == str(os.getpid()))
        else:
            check(root.resolve(strict=True) == root.absolute())
            check(membership.resolve(strict=True) == membership.absolute())
        rows = read(membership)
        unified = legacy = None
        seen = set()
        for row in rows.removesuffix("\n").split("\n"):
            ident, names, path = row.split(":", 2)
            check(ident not in seen and str(number(ident)) == ident)
            seen.add(ident)
            if ident == "0":
                check(not names)
                unified = parts(path)
            else:
                controllers = names.split(",")
                check(all(re.fullmatch(r"[a-zA-Z0-9_.=-]+", c) for c in controllers)
                      and len(controllers) == len(set(controllers)))
                if "memory" in controllers:
                    check(legacy is None)
                    legacy = parts(path)
        v1 = legacy is not None
        member = legacy if v1 else unified
        check(member is not None)
        cap, usage = (("memory.limit_in_bytes", "memory.usage_in_bytes") if v1
                      else ("memory.max", "memory.current"))

        table = membership.with_name("mountinfo")
        mount = snapshot = proc_mount = None
        prefix = ()
        if live or exists(table):
            snapshot = read(table)
            matches = []
            points = []
            for line in snapshot.removesuffix("\n").split("\n"):
                fields = line.split(" ")
                check(len(fields) >= 10 and fields[-4] == "-" and number(fields[0]) > 0
                      and re.fullmatch(r"[0-9]+:[0-9]+", fields[2]))
                point = fields[4].replace(r"\040", " ")
                points.append(point)
                if live and point == "/proc":
                    check(proc_mount is None and fields[3] == "/" and fields[-3] == "proc")
                    proc_mount = fields[0]
                if fields[-3] == ("cgroup" if v1 else "cgroup2"):
                    if not v1 or "memory" in fields[-1].split(","):
                        matches.append((fields[0], fields[3], point))
            (mount, origin, point), = matches
            if live:
                check(proc_mount is not None and proc_mount != mount)
                check(read(table, proc_mount) == snapshot and read(membership, proc_mount) == rows)
            prefix = parts(origin.replace(r"\040", " "))
            check(points.count(point) == 1 and not any(p.startswith(point + "/") for p in points))
            # Injected fixtures may mirror /sys/fs/cgroup under a temporary root.
            if not live and (point == "/sys/fs/cgroup" or point.startswith("/sys/fs/cgroup/")):
                base = root.joinpath(*parts(point)[3:])
            else:
                if not live and os.name == "nt" and point.startswith(root.drive + "/"):
                    parts(point[2:])
                else:
                    parts(point)
                base = Path(point)
            check(base.is_absolute() and (live or base.is_relative_to(root)))
        else:
            # Only explicitly injected trees can omit the kernel mount table.
            base = root / "memory" if v1 else root
            check(not v1 or exists(base))
        check(base.resolve(strict=True) == base.absolute() and base.is_dir())

        # Try both namespace coordinates, never search descendants or skip a
        # directory because its counters are inaccessible.
        candidates = {member}
        if prefix and member[:len(prefix)] == prefix:
            candidates.add(member[len(prefix):])
        found = []
        for candidate in candidates:
            directory = base
            for part in candidate:
                directory /= part
                if not exists(directory):
                    break
                check(stat.S_ISDIR(directory.lstat().st_mode)
                      and directory.resolve(strict=True) == directory.absolute())
            else:
                found.append(directory)
        check(len(found) <= 1)
        if not found and mount is None:
            raise FileNotFoundError
        leaf = found[0] if found else base

        def verify_pid():
            procs = leaf / "cgroup.procs"
            if live or not found or exists(procs):
                pids = read(procs, mount).splitlines()
                check(all(re.fullmatch("[0-9]+", pid) for pid in pids)
                      and pids.count(str(os.getpid())) == 1)

        verify_pid()
        directory = leaf
        bounded = False
        while True:
            if (not v1 and directory == base and directory != leaf and not prefix
                    and not exists(directory / cap)):
                # The actual v2 hierarchy root has no memory.max/current.
                check(not exists(directory / usage)
                      and "memory" in read(directory / "cgroup.controllers", mount).split())
                break
            limit = read(directory / cap, mount).removesuffix("\n")
            if v1 or limit != "max":
                used = number(read(directory / usage, mount).removesuffix("\n"))
                ceiling = number(limit)
                # v1 reports unlimited as LONG_MAX rounded down to a page.
                if not v1 or ceiling < (1 << 63) - 65536:
                    bounded = True
                    free = min(free, max(0, ceiling - used))
            elif mount is not None or exists(directory / usage):
                number(read(directory / usage, mount).removesuffix("\n"))
            if directory == base:
                break
            directory = directory.parent
        verify_pid()
        check(read(membership, proc_mount) == rows
              and (snapshot is None or read(table, proc_mount) == snapshot))
        return free if bounded else None

    live = membership == Path("/proc/self/cgroup") or root == Path("/sys/fs/cgroup")
    try:
        result = probe(host)
    except FileNotFoundError:
        raise FileNotFoundError("cgroup_missing") from None
    except OSError:
        raise OSError("cgroup_io") from None
    except (ValueError, RuntimeError):
        raise ValueError("cgroup_invalid") from None
    if result is None:
        raise ValueError("cgroup_unbounded")
    return result


def available():
    import psutil

    free = psutil.virtual_memory().available
    if sys.platform == "linux":
        free = cgroup_available(free)
    return Memory(free, 0)


def check_space(directory, size):
    if shutil.disk_usage(directory).free < size + 64 * MIB:
        raise OSError("insufficient private disk")


def private_directory(path):
    path.mkdir(mode=0o700, exist_ok=True)
    require(path.is_dir() and not path.is_symlink())
    if os.name == "posix":
        require(path.stat().st_uid == os.geteuid() and path.stat().st_mode & 0o077 == 0)


def _mount(fd):
    """Linux mount IDs also distinguish bind mounts of the same filesystem."""
    if sys.platform != "linux":
        return None
    fields = Path(f"/proc/self/fdinfo/{fd}").read_text("ascii").splitlines()
    value = next((line.split()[1] for line in fields if line.startswith("mnt_id:")), None)
    require(value is not None)
    return int(value)


def directory_identity(path):
    require(path.is_dir() and not path.is_symlink() and path.resolve() == path.absolute())
    if os.name == "nt":
        stat = path.stat()
        return stat.st_dev, stat.st_ino, None
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        stat = os.fstat(fd)
        return stat.st_dev, stat.st_ino, _mount(fd)
    finally:
        os.close(fd)


def same_storage(parent, child):
    expected = directory_identity(parent)
    observed = directory_identity(child)
    require(observed[::2] == expected[::2] and not child.is_mount())
    return observed


def check_file(directory, stream, name=None):
    fd = stream.fileno()
    stat = os.fstat(fd)
    require((stat.st_dev, _mount(fd)) == directory_identity(directory)[::2])
    if name is not None:
        require(os.path.samestat(stat, os.stat(name, follow_symlinks=False)))
    return stat
