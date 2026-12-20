"""Trusted stdin bootstrap for a single ordinary tagging session."""
import json
import os
import secrets
import shutil
import stat
import sys
import threading
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path

from Scripts.low_ram_monitor import (
    REASON_PRIVATE_LIMIT, REASON_RESERVE, REASON_RSS_LIMIT, LowRamMonitor, LowRamRefusal,
)

from . import cuda_service, runtime
from .archive_stream import V2
from .contract import PROTOCOL, Plan, digest, is_hex, require
from .manifest import LIMITS, MIB, Memory, Original, schedule

_CONFIG = {"session_id", "generation", "device", "directory", "wd_models",
           "yolo_models", "workspace", "entries", "profile"}
_ENTRY = {f.name for f in fields(Original)}
_LIMIT = 4 * MIB
_WINDOWS = os.name == "nt"
_WD_FILES = ("selected_tags.csv", "config.json", *cuda_service._WD_WEIGHTS,
             "preprocess.json", "tagger-source.json", cuda_service._REVISION_CACHE)


class CudaUnavailable(ValueError):
    """Only raised at the CUDA probe boundary, never inferred from error text."""


def _failure_reason(exc):
    if type(exc) is LowRamRefusal:
        reason = getattr(exc, "reason", None)
        if type(reason) is str and reason in (REASON_RESERVE, REASON_RSS_LIMIT, REASON_PRIVATE_LIMIT):
            return b"low_ram"
    if isinstance(exc, CudaUnavailable):
        return b"cuda_unavailable"
    if isinstance(exc, MemoryError):
        return b"memory"
    return b"startup or runtime"


def _cuda_memory():
    ram = runtime.available().ram
    try:
        return Memory(ram, cuda_service._cuda_free_vram())
    except (MemoryError, LowRamRefusal):
        raise
    except Exception as exc:
        raise CudaUnavailable() from exc


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def _invalid_constant(_):
    raise ValueError("invalid JSON number")


def read_bootstrap(stream, mode):
    require(mode in ("local", "remote"))
    require(sys.platform == "linux" or (mode == "local" and sys.platform == "win32"))
    line = stream.readline(_LIMIT + 1)
    require(len(line) <= _LIMIT and line.endswith(b"\n"))
    data = json.loads(line.decode("utf-8"), object_pairs_hook=_unique,
                      parse_constant=_invalid_constant)
    require(type(data) is dict and set(data) == {"token", "config"}
            and is_hex(data["token"], 64))
    config = data["config"]
    require(type(config) is dict and set(config) == _CONFIG)
    require(is_hex(config["session_id"]) and type(config["generation"]) is int
            and config["generation"] > 0)
    device = config["device"]
    require(device == "cuda" or (mode == "local" and device == "cpu"))
    workspace = config["workspace"]
    require(type(workspace) is dict and set(workspace) == {"ram", "vram"})
    cost = Memory(**workspace)
    require(cost.ram > 0 and (cost.vram > 0) == (device == "cuda"))
    for key in ("directory", "wd_models", "yolo_models"):
        path = config[key]
        require(type(path) is str and Path(path).is_absolute() and ".." not in Path(path).parts)
    require(type(config["profile"]) is dict and type(config["entries"]) is list
            and config["entries"] and all(type(e) is dict and set(e) == _ENTRY
                                          for e in config["entries"]))
    return data["token"], config


def _plain(path):
    if os.name == "nt":
        # lstat can follow non-name-surrogate reparse points on Windows.
        import ctypes

        flags = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        if flags == -1:
            raise ctypes.WinError()
        require(not flags & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return info


def _directory(path):
    require(path.is_absolute() and ".." not in path.parts)
    for part in (*reversed(path.parents), path):
        require(stat.S_ISDIR(_plain(part).st_mode))
    require(path.resolve(strict=True) == path)
    return path


def _under(root, name):
    relative = Path(name)
    require(relative.parts and not relative.anchor and ".." not in relative.parts)
    if os.name == "nt":
        require(all(":" not in p and not p.endswith((" ", ".")) and not Path(p).is_reserved()
                    for p in relative.parts))
    return root / relative


def _identity(info):
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_ino)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _check_open_file(root, path, stream, expected):
    observed = _identity(runtime.check_file(root, stream, path))
    # Windows 3.12 can report different ctime values via lstat and fstat.
    # Only the cross-view comparison omits it; each view keeps its own pin.
    require(observed[:-1] == expected[:-1] if _WINDOWS else observed == expected)
    require(_source(root, path) == expected)
    return observed


def _source(root, path):
    _directory(path.parent)
    identity = _identity(_plain(path))
    require(path.resolve(strict=True).is_relative_to(root))
    return identity


def _windows_fd(path, *, delete=False):
    """Pin an object without following reparse points. Deny rename during deletion."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # FILE_READ_ATTRIBUTES [+ DELETE], share read/write [+ delete], OPEN_EXISTING,
    # FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT.
    handle = create(str(path), 0x80 | (0x10000 if delete else 0), 3 if delete else 7,
                    None, 3, 0x02000000 | 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise


def _windows_delete(fd):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    delete = ctypes.c_ubyte(1)  # FILE_DISPOSITION_INFO.DeleteFile
    if not kernel.SetFileInformationByHandle(wintypes.HANDLE(msvcrt.get_osfhandle(fd)),
                                             4, ctypes.byref(delete), ctypes.sizeof(delete)):
        raise ctypes.WinError(ctypes.get_last_error())


def _rename_exclusive(parent, source, target):
    """Linux renameat2 with RENAME_NOREPLACE; never overwrite another entry."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(parent, os.fsencode(source), parent, os.fsencode(target), 1):
        raise OSError(ctypes.get_errno(), "snapshot rename refused")


def _linux_remove(parent, name, fd, is_dir):
    # unlinkat has no compare-and-delete operation. Retire the public name
    # first, then verify the object actually moved, in the same private dir.
    if is_dir:
        with os.scandir(fd) as entries:
            if next(entries, None) is not None:
                raise OSError("snapshot directory not empty")
    retired = ".retire-" + secrets.token_hex(16)
    _rename_exclusive(parent, name, retired)
    try:
        info = os.stat(retired, dir_fd=parent, follow_symlinks=False)
        require(os.path.samestat(info, os.fstat(fd)) and (is_dir or info.st_nlink == 1))
        remove = os.rmdir if is_dir else os.unlink
        remove(retired, dir_fd=parent)
    except BaseException:
        try:
            _rename_exclusive(parent, retired, name)
        except OSError:
            pass  # Never clobber a replacement to restore the old name.
        raise


class _Snapshot:
    """Only names created here are eligible for removal. Keep their inodes alive."""

    def __init__(self, directory, lifetime):
        self.directory = directory
        self.pins = {}
        self.handles = ExitStack()
        lifetime.push(self.cleanup)
        self._pin_directory(directory)
        self.private = directory / "models"
        self.mkdir(self.private)

    def _pin(self, path, fd, is_dir, created=None):
        release = self.handles.enter_context(ExitStack())
        release.callback(os.close, fd)
        info = os.fstat(fd)
        require(info.st_ino and os.path.samestat(info, _plain(path)))
        if created is not None:
            require(os.path.samestat(info, os.fstat(created)))
        require(stat.S_ISDIR(info.st_mode) if is_dir else
                stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        self.pins[path] = fd, is_dir, release

    def _pin_directory(self, path):
        if os.name == "nt":
            fd = _windows_fd(path)
        else:
            parent = self.pins.get(path.parent)
            fd = os.open(path.name if parent else path, os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=parent[0] if parent else None)
        self._pin(path, fd, True)

    def _verify(self, path):
        fd, is_dir, _ = self.pins[path]
        parent = self._verify(path.parent) if path != self.directory else None
        info = os.fstat(fd)
        require(os.path.samestat(info, _plain(path)))
        if not is_dir:
            require(info.st_nlink == 1)
        if parent is not None and os.name != "nt":
            named = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            require(os.path.samestat(info, named))
        return fd

    def mkdir(self, path):
        if path in self.pins:
            require(self.pins[path][1])
            return
        self.mkdir(path.parent)
        parent = self._verify(path.parent)
        if os.name == "nt":
            path.mkdir(mode=0o700)
        else:
            os.mkdir(path.name, mode=0o700, dir_fd=parent)
        self._pin_directory(path)
        runtime.same_storage(path.parent, path)

    def create(self, path):
        require(path.is_relative_to(self.private) and ".." not in path.parts)
        self.mkdir(path.parent)
        parent = self._verify(path.parent)
        if os.name == "nt":
            out = path.open("xb")
        else:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
            out = os.fdopen(fd, "wb")
        try:
            pin = _windows_fd(path) if os.name == "nt" else os.dup(out.fileno())
            self._pin(path, pin, False, created=out.fileno())
            self._verify(path)
            return out
        except BaseException:
            out.close()
            raise

    def _remove(self, path):
        fd, is_dir, release = self.pins[path]
        self._verify(path)
        if os.name == "nt":
            handle = _windows_fd(path, delete=True)
            try:
                require(os.path.samestat(os.fstat(handle), os.fstat(self._verify(path))))
                _windows_delete(handle)
            finally:
                os.close(handle)
        else:
            _linux_remove(self.pins[path.parent][0], path.name, fd, is_dir)
        # Windows completes disposition after the last handle closes. Release
        # each child before asking the OS to remove its empty parent.
        release.close()

    def cleanup(self, exc_type, exc, traceback):
        try:
            with self.handles:
                for path in reversed(self.pins):
                    if path != self.directory:
                        self._remove(path)
        except Exception as failure:
            # A resource pause promises that teardown completed. Never let
            # the original refusal (or an OOM in cleanup) make that claim.
            if exc_type is not None or isinstance(failure, (LowRamRefusal, MemoryError, CudaUnavailable)):
                raise RuntimeError("snapshot cleanup failed") from failure
            raise


def _settings(config, profile, directory, lifetime):
    wd = _directory(Path(config["wd_models"]))
    yolo = _directory(Path(config["yolo_models"]))
    model = profile["tagger"]["model"]
    try:
        _plain(wd / "selected_tags.csv")
    except FileNotFoundError:
        wd = _directory(_under(wd, model))
    snapshot = _Snapshot(directory, lifetime)
    private = snapshot.private
    files = []
    for name in _WD_FILES:
        path = wd / name
        try:
            identity = _source(wd, path)
        except FileNotFoundError:
            require(name not in ("selected_tags.csv", "config.json"))
            continue
        files.append((wd, path, private / "wd" / name, identity))
    require(any(path.name in cuda_service._WD_WEIGHTS for _, path, _, _ in files))
    detectors = {}
    for source in profile["detectors"]:
        if source["enabled"]:
            name = source["model_path"]
            path = _under(yolo, name)
            require(path.suffix.lower() in (".pt", ".pth"))
            if name not in detectors:
                target = private / f"detector-{len(detectors)}{path.suffix}"
                files.append((yolo, path, target, _source(yolo, path)))
                detectors[name] = target

    # Loaders reopen paths. Give them only session-private files, never a
    # checked source pathname that can be swapped before a later open.
    runtime.check_space(directory, sum(identity[2] for *_, identity in files))
    with ExitStack() as stack:
        opened = []
        for root, path, target, identity in files:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            stream = stack.enter_context(os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb"))
            descriptor = _check_open_file(root, path, stream, identity)
            opened.append((stream, root, path, target, identity, descriptor))
        for stream, root, path, target, identity, descriptor in opened:
            require(_check_open_file(root, path, stream, identity) == descriptor)
            with snapshot.create(target) as out:
                shutil.copyfileobj(stream, out, length=MIB)
                require(out.tell() == identity[2])
            require(_check_open_file(root, path, stream, identity) == descriptor)
    return dict(device=config["device"], wd_models={model: private / "wd"}, yolo_models=detectors)


def build_app(token, config):
    """Own the snapshot during setup, then transfer it to the serving scope."""
    with ExitStack() as lifetime:
        app, identity = _build_app(token, config, lifetime)
        app.state.model_cleanup = lifetime.pop_all()
        return app, identity


def _build_app(token, config, lifetime):
    from manager.optimizer_contract import validate_profile
    from .inference import Inference, create_tag_app, version_pin
    from .journal import initialize

    profile = validate_profile(config["profile"])
    entries = tuple(Original(**row) for row in config["entries"])
    ends = schedule(entries)
    workspace = Memory(**config["workspace"])
    device = config["device"]
    monitor = LowRamMonitor()

    def available():
        monitor.preflight()
        return _cuda_memory() if device == "cuda" else runtime.available()

    runtime.available().admit(Memory(workspace.ram, 0))
    available().admit(workspace)
    import torch

    try:
        require(torch.empty(1, device=device).device.type == device)
    except (RuntimeError, ValueError, AssertionError, OSError) as exc:
        if device != "cuda" or isinstance(exc, LowRamRefusal):
            raise
        if isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
            raise MemoryError() from exc
        raise CudaUnavailable() from exc
    available().admit(workspace)
    directory = Path(config["directory"])
    _directory(directory.parent)
    directory.mkdir(mode=0o700, exist_ok=False)
    runtime.private_directory(directory)
    settings = _settings(config, profile, directory, lifetime)
    wd = settings["wd_models"][profile["tagger"]["model"]]
    vocabulary = cuda_service._file_sha256(wd / "selected_tags.csv")
    plan = Plan(PROTOCOL, config["session_id"], config["generation"], "tag", "ordinary",
                None, tuple(e.commitment for e in entries), ends, digest([profile]), LIMITS,
                version_pin(settings, workspace, schema=V2), vocabulary)
    spec = Inference(plan, entries, (profile,))
    cuda_service._check_profiles(spec.profiles, settings["wd_models"], settings["yolo_models"],
                                 plan, vocabulary)
    grants = dict(protocol=PROTOCOL, session_id=plan.session_id, generation=plan.generation,
                  role=plan.role, plans=[plan.sha256])
    runtime.check_space(directory, sum(e.size for e in entries))
    path = directory / "journal.sqlite"
    journal_id = initialize(path, (plan,), grants)
    app = create_tag_app(spec=spec, path=path, token=token, journal_id=journal_id,
                         grants=grants, available=available, directory=directory,
                         settings=settings, workspace=workspace, schema=V2,
                         cdn_pins={e.ref: e.commitment for e in entries if e.cdn_md5 is not None})
    available().admit(workspace)
    return app, dict(session_id=plan.session_id, generation=plan.generation,
                     journal_id=journal_id, plan_sha256=plan.sha256,
                     device=device, versions_sha256=plan.versions_sha256)


def _serve(mode, app, identity, control, output):
    import uvicorn

    class Server(uvicorn.Server):
        async def main_loop(self):
            # Lifespan has acquired the journal and the real socket is listening.
            host, port = self.servers[0].sockets[0].getsockname()
            require(host == "127.0.0.1" and (mode == "local" or port == 8189))
            ready = dict(identity, pid=os.getpid(), port=port)
            try:
                output.write((json.dumps(ready, separators=(",", ":")) + "\n").encode("ascii"))
                output.flush()
            except BrokenPipeError:
                self.should_exit = True
            else:
                threading.Thread(target=self.wait_for_eof, daemon=True).start()
            await super().main_loop()

        def wait_for_eof(self):
            # No second command. A closed control pipe or extra input stops this session.
            try:
                with control:
                    control.read(1)
            finally:
                self.should_exit = True

    config = uvicorn.Config(app, host="127.0.0.1", port=0 if mode == "local" else 8189,
                            workers=1, lifespan="on", access_log=False, proxy_headers=False,
                            log_config=None, ws="none")
    server = Server(config)
    server.run()
    require(server.started)


class _BootstrapOutput:
    """Reserve stdout for one frame, including a partially written ready."""

    def __init__(self, stream):
        self.stream = stream
        self.sent = False

    def write(self, data):
        require(not self.sent)
        self.sent = True
        self.stream.write(data)

    def flush(self):
        self.stream.flush()


def _run(mode, control, output, errors):
    reply = _BootstrapOutput(output)
    try:
        token, config = read_bootstrap(control, mode)
        if config["device"] == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        app, identity = build_app(token, config)
        with app.state.model_cleanup:
            _serve(mode, app, identity, control, reply)
    except (Exception, SystemExit) as exc:
        reason = _failure_reason(exc)
        if mode == "local" and not reply.sent and reason in (b"memory", b"low_ram", b"cuda_unavailable"):
            try:
                reply.write(b'{"refused":"' + reason + b'"}\n')
                reply.flush()
            except BrokenPipeError:
                pass
        errors.write(b"standalone: " + reason + b" refused\n")
        return 2
    return 0


def main():
    # Keep only private copies of the pipes. Also silence native writes, library
    # handlers created before startup and uvicorn's request/error logging.
    with os.fdopen(os.dup(1), "wb") as output, os.fdopen(os.dup(2), "wb") as errors:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        # Use the same private buffer for the line and EOF, including read-ahead.
        control = os.fdopen(os.dup(0), "rb")
        return _run(sys.argv[1] if len(sys.argv) == 2 else None, control, output, errors)


if __name__ == "__main__":
    raise SystemExit(main())
