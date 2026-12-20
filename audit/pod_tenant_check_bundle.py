"""Offline operator tool. Run this trusted script with Python -ISB.

build DIRECTORY prints only CHECK; verify DIRECTORY CHECK takes an independent
pin. Both require an absolute local DIRECTORY without '..'; Windows requires
a drive letter, with no UNC, device paths or alternate streams.
Use an existing operator-private local parent, with no concurrent writers
and a private inheritable ACL on Windows. A failed build reserves its directory.
"""

import argparse
import ast
from hashlib import sha256
import os
from pathlib import Path
import re
import stat


SOURCE = Path(__file__).absolute().parent
VERIFY_HELP = (
    "Verify local staging against an independent CHECK. A private staging area "
    "under /tmp can pass. On the POSIX install host every ancestor of CHECKDIR "
    "must additionally be owned by root or the current user and must not be "
    "group- or world-writable, even with the sticky bit."
)
FILES = ("pod_cuda_image.py", "pod_cuda_linux.lock", "pod_standalone_bundle.py",
         "pod_standalone_models.py", "pod_tenant_install.py", "remote_package.py")


def _require(ok):
    if not ok:
        raise ValueError("check bundle refused")


def _info(path):
    info = path.lstat()
    _require(not stat.S_ISLNK(info.st_mode)
             and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return info


def _directory(path, private=False):
    info = _info(path)
    _require(stat.S_ISDIR(info.st_mode))
    if private and os.name == "posix":
        _require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700)


def _parents(directory):
    # Reject namespace prefixes before pathlib can normalize leading separators.
    raw = os.fspath(directory)
    _require(not raw.startswith(("//", "\\\\")))
    if os.name == "nt":
        _require(re.match(r"^[A-Za-z]:[\\/]", raw))
    path = Path(raw)
    _require(path.is_absolute() and path.name and ".." not in path.parts)
    for part in path.parts[1:]:
        _require(":" not in part)
        if os.name == "nt":
            _require(not part.endswith((" ", ".")) and not re.fullmatch(
                r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
                part.partition(".")[0].rstrip(" "), re.IGNORECASE))
    for parent in reversed(path.parents):
        _directory(parent)
    return path


def _read(path, private=True):
    info = _info(path)
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
             and 0 < info.st_size <= 2 << 20)
    if private and os.name == "posix":
        _require(info.st_uid == os.geteuid() and not info.st_mode & 0o022)
    with path.open("rb") as stream:
        _require(os.path.samestat(info, os.fstat(stream.fileno())))
        data = stream.read(info.st_size + 1)
        _require(len(data) == info.st_size and os.path.samestat(info, _info(path)))
        return data


def _write(path, data):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(data)


def _record(files):
    return "".join(f"{sha256(files[name]).hexdigest()}  audit/{name}\n"
                   for name in FILES).encode("ascii")


def verify(directory, pin):
    _require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin))
    root = _parents(directory)
    for folder, names in ((root, {"check", "check.sha256"}),
                          (root / "check", {"audit"}),
                          (root / "check" / "audit", set(FILES))):
        _directory(folder, private=True)
        _require(set(os.listdir(folder)) == names)
    record = _read(root / "check.sha256")
    _require(sha256(record).hexdigest() == pin)
    # Never use paths supplied by the record, even after checking its digest.
    actual = _record({name: _read(root / "check" / "audit" / name) for name in FILES})
    _require(actual == record)


def build(directory):
    root = _parents(directory)
    _parents(SOURCE)
    _directory(SOURCE)
    _require(not root.parent.resolve(strict=True).is_relative_to(
        SOURCE.parent.resolve(strict=True)))
    files = {name: _read(SOURCE / name, private=False) for name in FILES}
    # Check the literal contract in the very bytes being packaged, without import.
    tree = ast.parse(files["pod_tenant_install.py"].decode("utf-8"))
    declarations = [node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "FILES" for t in node.targets)]
    _require(len(declarations) == 1 and ast.literal_eval(declarations[0]) == FILES)
    record = _record(files)
    audit = root / "check" / "audit"
    for folder in (root, root / "check", audit):
        folder.mkdir(mode=0o700)
        _directory(folder, private=True)
    for name, data in files.items():
        _write(audit / name, data)
    _write(root / "check.sha256", record)
    pin = sha256(record).hexdigest()
    verify(root, pin)
    return pin


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build", description=__doc__).add_argument("directory")
    check = commands.add_parser("verify", description=VERIFY_HELP + " " + __doc__,
                                help=VERIFY_HELP)
    check.add_argument("directory")
    check.add_argument("pin")
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            print(build(args.directory))
        else:
            verify(args.directory, args.pin)
    except (OSError, ValueError, SyntaxError):
        parser.exit(1, "check bundle refused\n")


if __name__ == "__main__":
    main()
