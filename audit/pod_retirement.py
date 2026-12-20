"""Offline operator check and in-memory pod-compute-v1 simulation only.

The operator supplies fresh Rental destroy terms and an independently pinned
complete export manifest digest from the trusted plan, never from the copy.
The result describes this instant only; it is not a reusable capability.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat

from .remote_package import _checked_path
from .remote_rental import Blocked, Rental, digest, identifier, number


def _require(ok, reason):
    if not ok:
        raise Blocked(reason)


def retirement_challenge(terms, session, trusted_digest):
    """Display alongside the terms, session and external pin for explicit approval."""
    _require(type(trusted_digest) is str and re.fullmatch("[0-9a-f]{64}", trusted_digest),
             "Missing trusted manifest digest")
    return "destroy pod-compute-v1 " + digest(dict(terms=terms, session=identifier(session),
                                                    manifest_sha256=trusted_digest))


def _check_state(state, terms, confirmation, trusted_digest, now):
    _require(all(state.get(k) == "stopped" for k in ("status", "observed", "desired"))
             and state["pending"] is None and state.get("compatible") is True,
             "Stop not confirmed")
    price = state["price"]
    disk = number(price["stopped_kop_h"])
    _require(state.get("currency") == "RUB" and state.get("billing_unverified", False) is False
             and number(state["cost_kop"]) >= number(state["initial_cost"])
             and number(state["disk_kop_h"]) == disk and number(state["disk_kop_day"]) == 24 * disk,
             "Unverified billing")
    issued = terms["issued"]
    _require(type(issued) in (float, int) and 0 <= now - issued <= 60, "Stale approval")
    expected = dict(action="destroy", disposition="copy-verified", account=identifier(state["account"]),
                    id=identifier(state["id"]), name=identifier(state["name"]),
                    generation=number(state["generation"], 1), running_kop_h=number(price["running_kop_h"]),
                    stopped_kop_h=disk, issued=issued, nonce=identifier(terms["nonce"]))
    # Canonical comparison also distinguishes true from 1, and 1.0 from 1.
    _require(digest(terms) == digest(expected)
             and type(confirmation) is str
             and confirmation == retirement_challenge(expected, state["session"], trusted_digest),
             "Explicit approval for this rental and current rates required")


@lru_cache(maxsize=1)
def _windows_api():
    """Cache only API declarations, never handles or file metadata."""
    import ctypes as c
    from ctypes import wintypes as w

    class FileId(c.Structure):
        _fields_ = [("volume", c.c_uint64), ("identity", c.c_ubyte * 16)]

    class Basic(c.Structure):
        _fields_ = [(k, c.c_int64) for k in ("created", "access", "written", "changed")] + [
            ("attributes", w.DWORD)]

    class Standard(c.Structure):
        _fields_ = [("allocation", c.c_int64), ("size", c.c_int64), ("links", w.DWORD),
                    ("deleting", c.c_ubyte), ("directory", c.c_ubyte)]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    query.restype = w.BOOL
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.CloseHandle.restype = w.BOOL
    return kernel, FileId, Basic, Standard


def _windows_stamp(path, fd=None):
    """Compare native handles: DirEntry.stat can omit identity and stat/fstat
    may expose different ID widths, modes or timestamps. No partial-ID fallback.
    """
    import ctypes as c
    import msvcrt

    kernel, FileId, Basic, Standard = _windows_api()
    if fd is None:
        # READ_ATTRIBUTES, share all, OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT.
        handle = kernel.CreateFileW(str(path), 0x80, 7, None, 3, 0x02200000, None)
        if handle == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
    else:
        handle = msvcrt.get_osfhandle(fd)
    try:
        key, basic, standard = FileId(), Basic(), Standard()
        for kind, data in ((18, key), (0, basic), (1, standard)):
            if not kernel.GetFileInformationByHandleEx(handle, kind, c.byref(data), c.sizeof(data)):
                raise c.WinError(c.get_last_error())
        _require(any(key.identity) and not standard.deleting
                 and not basic.attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                 and (standard.directory or standard.links == 1), "Unsafe Windows export")
        return (key.volume, bytes(key.identity), basic.attributes, basic.created, basic.written,
                basic.changed, standard.size, standard.links, standard.directory)
    finally:
        if fd is None:
            kernel.CloseHandle(handle)


def _stamp(path, info=None, *, fd=None):
    if os.name == "nt":
        return _windows_stamp(path, fd)
    if fd is not None:
        info = os.fstat(fd)
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _inventory(root, files):
    """Enumerate actual names; never open a path taken from a manifest."""
    directories = {""}
    for name, entry in files.items():
        _require(type(name) is str and name and "\\" not in name and ":" not in name
                 and all(p and not p.endswith((".", " ")) and not re.search(r'[<>"/|?*\x00-\x1f]', p)
                         and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]",
                                              p.split(".")[0].rstrip(), re.I)
                         for p in name.split("/")),
                 "Unsafe export name")
        _require(type(entry) is dict and set(entry) == {"size", "sha256"}
                 and re.fullmatch("[0-9a-f]{64}", entry["sha256"]), "Invalid file receipt")
        number(entry["size"])
        directories.update(str(p) for p in PurePosixPath(name).parents if p.parts)
    _require(len({p.casefold() for p in (*files, *directories)}) == len(files) + len(directories),
             "Ambiguous export names")
    pending = [root]
    found = {}
    while pending:
        path, info = _checked_path(pending.pop())
        name = path.relative_to(root).as_posix() if path != root else ""
        if stat.S_ISDIR(info.st_mode):
            _require(name in directories, "Unexpected directory")
            pending.extend(path.iterdir())
        else:
            _require(name in files and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                     and info.st_size == files[name]["size"], "Unexpected, linked or truncated file")
        found[name] = _stamp(path, info)
    _require(found.keys() == directories.union(files), "Incomplete export")
    return found


def _verify_file(path, entry, stamp):
    _, info = _checked_path(path)
    _require(_stamp(path, info) == stamp, "File replaced")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        _require(_stamp(path, fd=stream.fileno()) == stamp, "File changed on open")
        sha = hashlib.sha256()
        remaining = entry["size"]
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            _require(chunk, "Short export")
            sha.update(chunk)
            remaining -= len(chunk)
        _require(not stream.read(1) and sha.hexdigest() == entry["sha256"]
                 and _stamp(path, fd=stream.fileno()) == stamp, "Export integrity failure")


@contextmanager
def _verified(*, ownership, rental, terms, confirmation, root, manifest, trusted_digest):
    """Hold the journal lock at handoff only. `root` is a private, quiescent local export.

    Manifest: account, session, generation, id (Rental binding), complete=True,
    files={relative POSIX name: {size, sha256}}. Pin with remote_rental.digest.
    No access to Rental.terms/apply/reconcile: those can contact the provider.
    """
    _require(ownership == "rented" and isinstance(rental, Rental), "Rental only")
    try:
        terms, manifest = deepcopy(terms), deepcopy(manifest)
        with rental.locked() as current:
            _check_state(current, terms, confirmation, trusted_digest, rental.clock())
            snapshot = deepcopy(current)
        _require(type(manifest) is dict and digest(manifest) == trusted_digest
                 and set(manifest) == {"account", "session", "generation", "id", "complete", "files"}
                 and manifest["complete"] is True and type(manifest["files"]) is dict and manifest["files"]
                 and type(manifest["generation"]) is int
                 and Rental._binding(manifest) == Rental._binding(snapshot), "Missing or stale export")
        root = Path(root)
        _require(not root.drive.startswith("\\\\") and not str(root).startswith("//"), "Local copy required")
        root, _ = _checked_path(root)
        files = manifest["files"]
        before = _inventory(root, files)
        for name, entry in files.items():
            _verify_file(root / name, entry, before[name])
        _require(before == _inventory(root, files), "Export changed during verification")
        with rental.locked() as current:
            Rental._validate_observation(snapshot, current)
            _check_state(current, terms, confirmation, trusted_digest, rental.clock())
            yield current
    except Blocked:
        raise
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise Blocked("Invalid retirement evidence") from exc


def retirement_preflight(**evidence):
    """Read-only preview; never accepted as authorization by the operator gate."""
    with _verified(**evidence):
        return True


@dataclass
class SimulatedInstance:
    """In-memory provider observation only. No transport or action callback."""
    account: str
    node: dict
    calls: list = field(default_factory=list)


def simulate_pod_destroy(*, simulator, **evidence):
    """Mandatory pod-compute-v1 operator gate for the simulated transition."""
    _require(type(simulator) is SimulatedInstance and type(simulator.node) is dict
             and type(simulator.calls) is list, "Simulator required")
    with _verified(**evidence) as current:
        node = simulator.node
        _require(simulator.account == current["account"] and node["id"] == current["id"]
                 and node["name"] == current["name"] and Rental.compatible(current, node)
                 and node["status"] == node["desired_state"] == "stopped"
                 and number(node["cost_so_far_kop"]) == current["cost_kop"]
                 and digest(node["price"]) == digest(current["price"]),
                 "Simulated provider changed; reconcile and approve again")
        node.update(status="destroyed", desired_state="destroyed")
        simulator.calls.append(("destroy", current["id"]))
