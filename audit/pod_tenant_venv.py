"""Shared operator source for Linux installation and pre-launch measurement."""
import inspect


def venv_digest(venv):
    """Measure an absolute venv path without loading any of its code.

    Requires a private tree with no other writers. The caller owns the alarm.
    Inode/timestamp snapshots detect changes; they are not part of the pin.
    """
    import hashlib
    import os
    from pathlib import Path
    import stat

    def check(ok):
        if not ok:
            raise ValueError("unsafe venv")

    def mount(fd):
        with open(f"/proc/self/fdinfo/{fd}", "rb") as stream:
            value, = [line.split()[1] for line in stream if line.startswith(b"mnt_id:")]
        return int(value)

    def identity(info):
        return (info.st_dev, info.st_ino, info.st_uid, info.st_gid, info.st_mode,
                info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def mode_of(rel):
        check(rel in snapshot)
        return snapshot[rel].st_mode

    tree = hashlib.sha256(b"pod-tenant-venv-v2\0")
    snapshot = {}
    uid = os.getuid()

    def visit(parent, name, rel, verify):
        before = os.stat(name, dir_fd=parent, follow_symlinks=False)
        key = identity(before)
        mode = before.st_mode
        check(before.st_uid == uid)
        if verify:
            check(rel in snapshot and identity(snapshot[rel]) == key)
        else:
            snapshot[rel] = before
            tree.update(len(rel).to_bytes(8, "big") + rel + mode.to_bytes(4, "big"))
        fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
        try:
            check(identity(os.fstat(fd)) == key and mount(fd) == volume)
            if stat.S_ISLNK(mode):
                check(rel == b"lib64" and before.st_nlink == 1
                      and os.readlink(b"", dir_fd=fd) == b"lib")
                if not verify:
                    tree.update(b"lib")
            elif stat.S_ISDIR(mode):
                check(not mode & 0o6022)
                for child in sorted(map(os.fsencode, os.listdir(f"/proc/self/fd/{fd}"))):
                    visit(fd, child, rel + b"/" + child if rel else child, verify)
            else:
                check(stat.S_ISREG(mode) and before.st_nlink == 1 and not mode & 0o6022)
                if not verify:
                    remaining = before.st_size
                    tree.update(remaining.to_bytes(8, "big"))
                    with open(f"/proc/self/fd/{fd}", "rb") as stream:
                        check(identity(os.fstat(stream.fileno())) == key)
                        while remaining:
                            block = stream.read(min(remaining, 1 << 20))
                            check(block)
                            tree.update(block)
                            remaining -= len(block)
                        check(not stream.read(1))
            check(identity(os.fstat(fd)) == key)
            check(identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) == key)
        finally:
            os.close(fd)

    path = Path(venv)
    check(path.anchor == "/" and path.name and ".." not in path.parts)
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open("/", flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        volume = mount(parent)
        visit(parent, path.name, b"", False)
        check(stat.S_ISDIR(mode_of(b"lib")) and stat.S_ISREG(mode_of(b"pyvenv.cfg"))
              and stat.S_ISREG(mode_of(b"bin/python")) and mode_of(b"bin/python") & 0o100)
        visit(parent, path.name, b"", True)
        check(path.resolve(strict=True) == path and identity(path.lstat()) == identity(snapshot[b""]))
        return tree.hexdigest()
    finally:
        os.close(parent)


VENV_DIGEST_SOURCE = inspect.getsource(venv_digest)
