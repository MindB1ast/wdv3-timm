"""Own a private standalone server. The caller reconciles jobs before close."""
import json
import math
import os
from pathlib import Path
import queue
import secrets
import subprocess
import threading
import time

import psutil

from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor, LowRamRefusal
from .pod_client import canonical, hex_id
from .pod_transport import remaining, unique


_ROOT = Path(__file__).resolve().parents[1]
_LIMIT = 4 * 1024 * 1024
_CLEANUP_SECONDS = 5.0  # one shared deadline for pipes, process handles and tree
_WINDOWS = os.name == "nt"
_CONNECTION_SLOT = threading.Lock()
_CONFIG = {"session_id", "generation", "device", "directory", "wd_models", "yolo_models",
           "workspace", "entries", "profile"}
_FIELDS = {"pid", "port", "session_id", "generation", "journal_id", "plan_sha256",
           "versions_sha256", "device"}


class LocalResourceRefused(RuntimeError):
    """Local bootstrap refused resources and the process tree exited."""

    def __init__(self, code):
        if type(code) is not str or code not in ("memory", "low_ram", "cuda_unavailable"):
            raise ValueError("invalid local resource code")
        self.code = code
        super().__init__(code)


class LocalServerExit(RuntimeError):
    """Tree confirmed empty, but the server or its launcher did not exit cleanly."""

    def __init__(self, returncode, launcher_returncode=0):
        self.returncode = returncode
        self.launcher_returncode = launcher_returncode
        super().__init__(f"abnormal local server exit: server={returncode}, launcher={launcher_returncode}")


def _check(ok):
    if not ok:
        raise RuntimeError("local server identity not verified")


def _remaining(end):
    seconds = end - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("local server deadline exceeded")
    return seconds


def _bounded(end, operation, *, slot=None, health=False):
    # A server may neither consume its input nor produce a line. Never join
    # a blocked pipe operation, or propagate its potentially private output.
    result = queue.Queue()

    def run():
        try:
            outcome = (True, operation())
        except LowRamRefusal as error:
            # Only the local health verifier's guard is a trusted typed
            # failure. Never forward arbitrary transport or pipe exceptions.
            outcome = (False, error if health else None)
        except Exception:
            outcome = (False, None)
        finally:
            # A caller timing out does not cancel the underlying OS query.
            if slot is not None:
                slot.release()
        result.put(outcome)

    # Acquire before spawning: a stalled scan must not accumulate even
    # waiting threads across transports or server generations.
    if slot is not None and not slot.acquire(timeout=_remaining(end)):
        raise TimeoutError("local server connection scan busy")
    try:
        _remaining(end)
        threading.Thread(target=run, daemon=True).start()
    except Exception:
        if slot is not None:
            slot.release()
        raise
    try:
        ok, value = result.get(timeout=_remaining(end))
    except queue.Empty:
        raise TimeoutError("local server deadline exceeded") from None
    _remaining(end)
    if not ok:
        if isinstance(value, LowRamRefusal):
            raise value
        raise RuntimeError("local server handshake failed")
    return value


def _exchange(proc, line):
    with proc.stdout as reader:
        data = memoryview(line)
        while data:
            count = proc.stdin.write(data)
            _check(count)
            data = data[count:]
        raw = reader.readline(8193)
        _check(len(raw) <= 8192 and raw.endswith(b"\n"))
        frame = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        if type(frame) is dict and "refused" in frame:
            # A refusal is terminal, unlike ready. Reject a second frame.
            proc.stdin.close()
            _check(reader.read(1) == b"")
        return frame


def _listener(connections, pid, port):
    # A process-local socket listing alone cannot rule out a second owner.
    listeners = [c for c in connections
                 if c.status == psutil.CONN_LISTEN and c.laddr.port == port]
    _check(len(listeners) == 1 and listeners[0].pid == pid
           and listeners[0].laddr.ip == "127.0.0.1")


def _accepted(connections, pid, server, client):
    # The listener may have been replaced between connect and verification.
    # Only the reverse tuple identifies the peer of this particular socket.
    peers = [c for c in connections if c.status == psutil.CONN_ESTABLISHED
             and c.laddr == server and c.raddr == client]
    _check(len(peers) <= 1)
    if not peers or peers[0].pid is None:
        return False  # Linux can expose the connection before accept assigns an fd.
    _check(peers[0].pid == pid)
    return True


class _Process:
    """Keep the Windows process object alive, even across PID reuse."""

    def __init__(self, process):
        self.pid = process.pid
        self.created = process.create_time()
        self.handle = None
        self.returncode = None
        if _WINDOWS:
            import _winapi
            # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION for IsProcessInJob.
            self.handle = _winapi.OpenProcess(0x00101000, False, self.pid)

    def live(self):
        if self.handle is not None:
            import _winapi
            _check(_winapi.WaitForSingleObject(self.handle, 0) == _winapi.WAIT_TIMEOUT)
        current = psutil.Process(self.pid)
        _check(current.create_time() == self.created)
        return current

    def finish(self, end):
        if self.handle is not None:
            import _winapi
            ms = min(0xfffffffe, math.ceil(_remaining(end) * 1000))
            if _winapi.WaitForSingleObject(self.handle, ms) != _winapi.WAIT_OBJECT_0:
                raise TimeoutError("local server descendant exit not confirmed")
            try:
                self.returncode = _winapi.GetExitCodeProcess(self.handle)
            except OSError:
                # Missing status is not success, but does not invalidate a
                # separate zero active-process count from the Job.
                self.returncode = None
            _winapi.CloseHandle(self.handle)
            self.handle = None


class _WindowsJob:
    """Private, non-inheritable Job with default limits (no breakaway)."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes as w

        class Accounting(ctypes.Structure):
            _fields_ = [("times", ctypes.c_longlong * 4), ("faults", w.DWORD),
                        ("total", w.DWORD), ("active", w.DWORD), ("terminated", w.DWORD)]

        self.accounting = Accounting
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = w.HANDLE
        self.kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.kernel.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]
        self.kernel.QueryInformationJobObject.argtypes = [
            w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes = [w.HANDLE]
        # Popen closes the primary thread handle. Resume only via the process
        # handle returned by CreateProcess, never a PID lookup.
        self.resume = ctypes.WinDLL("ntdll").NtResumeProcess
        self.resume.argtypes = [w.HANDLE]
        self.resume.restype = w.LONG
        self.handle = self.kernel.CreateJobObjectW(None, None)
        _check(self.handle)

    def attach(self, proc):
        _check(self.kernel.AssignProcessToJobObject(self.handle, int(proc._handle)))
        _check(self.resume(int(proc._handle)) == 0)

    def contains(self, handle):
        import ctypes
        from ctypes import wintypes as w
        member = w.BOOL()
        _check(self.kernel.IsProcessInJob(handle, self.handle, ctypes.byref(member)))
        return bool(member.value)

    def active(self):
        import ctypes
        info = self.accounting()
        # JobObjectBasicAccountingInformation includes all live descendants,
        # even after the launcher and the server have both exited.
        _check(self.kernel.QueryInformationJobObject(
            self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None))
        return info.active

    def close(self):
        _check(self.kernel.CloseHandle(self.handle))
        self.handle = None


class _Launch:
    """One generation. Old transports retain only their revoked verifier."""

    def __init__(self, python, timeout, end):
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR")
               if k in os.environ}
        env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1")
        # Native model libraries consult PATH. Do not copy user search paths.
        system = Path(env.get("SystemRoot", r"C:\Windows")) / "System32"
        env["PATH"] = os.pathsep.join((str(python.parent), str(system) if _WINDOWS else os.defpath))
        self.chain = []
        self.timeout = timeout
        self.start_deadline = end
        self.port = None
        self.active = False
        self.exchanged = False
        self.job = _WindowsJob() if _WINDOWS else None
        command = [str(python), "-B", "-m", "wdv3_server.standalone", "local"]
        if not _WINDOWS:
            command = [str(python), "-I", "-S", "-B", str(Path(__file__).with_name("pod_supervisor.py"))]
        try:
            self.proc = subprocess.Popen(
                command,
                cwd=_ROOT, env=env, shell=False, close_fds=True, bufsize=0,
                creationflags=0x00000004 if _WINDOWS else 0,  # CREATE_SUSPENDED
                start_new_session=not _WINDOWS,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL if _WINDOWS else subprocess.PIPE,
            )
        except BaseException:
            if self.job is not None:
                self.job.close()
            raise

    def activate(self):
        if self.job is not None:
            try:
                self.job.attach(self.proc)
            except BaseException:
                # Only this suspended Popen's original Windows HANDLE. No
                # bootstrap has been sent and EOF cannot wake a suspended task.
                self.proc.terminate()
                raise
        else:
            _check(os.getsid(self.proc.pid) == self.proc.pid == os.getpgid(self.proc.pid))
        self.chain.append(_Process(psutil.Process(self.proc.pid)))
        if self.job is None:
            status = _bounded(self.start_deadline, lambda: self.proc.stderr.readline(32))
            _check(status.startswith(b"PID ") and status.endswith(b"\n") and status[4:-1].isdigit())
            pid = int(status[4:-1])
            _check(0 < pid < 2**31 and pid != self.proc.pid)
            server = psutil.Process(pid)
            _check(server.ppid() == self.proc.pid and server.create_time() >= self.chain[0].created
                   and self.proc.poll() is None)
            self.chain.append(_Process(server))

    def bind(self, pid, port):
        # Linux pins the direct server before bootstrap. Windows venv
        # redirectors wait for the interpreter; pin every link.
        root = self.chain[0]
        if self.job is None:
            _check(pid == self.chain[1].pid)
        elif pid != root.pid:
            branch = []
            current = psutil.Process(pid)
            while current.pid != root.pid:
                _check(len(branch) < 16 and current.create_time() >= root.created)
                branch.append(current)
                current = current.parent()
                _check(current is not None)
            _check(current.create_time() == root.created)
            for child in reversed(branch):
                self.chain.append(_Process(child))
        self.port = port
        self.active = True
        self.verify()

    def _lineage(self):
        _check(self.active and self.proc.poll() is None)
        parent = None
        for item in self.chain:
            current = item.live()
            if self.job is not None:
                _check(self.job.contains(item.handle))
            if parent is not None:
                _check(current.ppid() == parent.pid and item.created >= parent.created)
            parent = item
        _check(self.proc.poll() is None and self.active)

    def verify(self, sock=None, *, deadline=None):
        budget = min(self.timeout, 2.0)
        if sock is not None:
            timeout = sock.gettimeout()
            budget = min(budget, 0.5, timeout if timeout is not None else 0.5)
            server = ("127.0.0.1", self.port)
            client = sock.getsockname()
            _check(sock.getpeername() == server and client[0] == server[0]
                   and 0 < client[1] <= 65535 and client != server)
        end = time.monotonic() + remaining(budget)
        if deadline is not None:
            _check(math.isfinite(deadline))
            end = min(end, deadline)
            _remaining(end)
        if self.start_deadline is not None:
            end = min(end, self.start_deadline)
        self._lineage()
        LowRamMonitor(LowRamLimits(reserve_mib=768)).preflight()
        pid = self.chain[-1].pid
        while True:
            connections = _bounded(end, lambda: psutil.net_connections(kind="tcp"),
                                   slot=_CONNECTION_SLOT)
            _listener(connections, pid, self.port)
            self._lineage()
            _remaining(end)
            if sock is None:
                return
            if _accepted(connections, pid, server, client):
                _check(sock.getsockname() == client and sock.getpeername() == server)
                _remaining(end)
                return
            time.sleep(min(0.01, _remaining(end)))
            _remaining(end)

    def _close_pipes(self):
        self.proc.stdin.close()
        self.proc.stdout.close()

    def close(self, end):
        self.active = False
        if self.exchanged:
            self._close_pipes()
        else:
            # Windows CRT close can wait for an outstanding pipe read/write.
            _bounded(end, self._close_pipes)
        try:
            status = self.proc.wait(timeout=_remaining(end))
        except subprocess.TimeoutExpired:
            raise TimeoutError("local server exit not confirmed") from None
        for item in reversed(self.chain):
            item.finish(end)
        if self.job is not None:
            while self.job.active():
                time.sleep(min(0.02, _remaining(end)))
            self.job.close()
            if len(self.chain) > 1:
                return self.chain[-1].returncode, status
            return status, 0
        # A zero supervisor exit is not the server's return code. EMPTY
        # certifies ECHILD even when the subsequent exit record is absent.
        with self.proc.stderr as control:
            _check(status == 0 and not control.closed and control.readline(32) == b"EMPTY\n")
            record = control.readline(32)
        if record.startswith(b"EXIT ") and record.endswith(b"\n"):
            try:
                code = int(record[5:-1])
            except ValueError:
                pass
            else:
                if -127 <= code <= 255 and record == f"EXIT {code}\n".encode("ascii"):
                    return code, status
        return None, status


class LocalServer:
    """Serial lifecycle; a failed shutdown blocks reuse until exit is proved."""

    def __init__(self, python: Path, *, timeout=30):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid local server timeout")
        # Resolving symlinks would bypass a Linux virtual environment.
        self.python = python.absolute()
        self.timeout = timeout
        self._launch = None
        self._generations = {}
        self.transport = None
        self.node = None
        self.returncode = None

    @property
    def tree_empty(self):
        return self._launch is None

    def start(self, config: dict) -> dict:
        from .pod_loopback import LoopbackTransport

        _check(self._launch is None and type(config) is dict and config.keys() == _CONFIG)
        session = config.get("session_id")
        generation = config.get("generation")
        device = config.get("device")
        _check(hex_id(session) and type(generation) is int
               and self._generations.get(session, 0) < generation < 2**63
               and device in ("cpu", "cuda"))
        token = secrets.token_hex(32)
        line = canonical(dict(token=token, config=config)) + b"\n"
        _check(len(line) <= _LIMIT)
        LowRamMonitor(LowRamLimits(reserve_mib=768)).preflight()
        end = time.monotonic() + self.timeout
        launch = self._launch = _Launch(self.python, self.timeout, end)
        self.returncode = None
        self._generations[session] = generation
        try:
            launch.activate()
            ready = _bounded(end, lambda: _exchange(launch.proc, line))
            launch.exchanged = True
        except BaseException as error:
            self._cleanup_after_error(error)
            raise
        if type(ready) is dict and "refused" in ready:
            # Outside the startup-error handler: never retry a timed-out
            # cleanup or convert an unconfirmed exit into a resource refusal.
            launcher = self._finish_launch()
            if self.returncode == 0 and launcher == 0:
                raise RuntimeError("unexpected clean exit during local bootstrap")
            if self.returncode != 2 or launcher != 0:
                raise LocalServerExit(self.returncode, launcher)
            _check(ready.keys() == {"refused"})
            raise LocalResourceRefused(ready["refused"])
        try:
            _check(type(ready) is dict and ready.keys() == _FIELDS
                   and type(ready["pid"]) is int and 0 < ready["pid"] < 2**32
                   and type(ready["port"]) is int and 0 < ready["port"] <= 65535
                   and ready["session_id"] == session and ready["device"] == device
                   and type(ready["generation"]) is int and ready["generation"] == generation
                   and hex_id(ready["journal_id"]) and hex_id(ready["plan_sha256"], 64)
                   and hex_id(ready["versions_sha256"], 64)
                   and token not in (ready["plan_sha256"], ready["versions_sha256"]))
            launch.bind(ready["pid"], ready["port"])
            node = secrets.token_hex(32)
            transport = LoopbackTransport(port=ready["port"], token=token, node=node,
                                          verify=launch.verify)
            health = _bounded(end, lambda: transport.request("GET", "/v1/health"), health=True)
            _check(type(health) is dict and health.get("ready") is True
                   and type(health.get("generation")) is int
                   and health == dict(protocol="pod-compute-v1", session_id=session,
                                      generation=generation, journal_id=ready["journal_id"],
                                      ready=True))
            launch.verify()
            _remaining(end)
            launch.start_deadline = None
            self.transport = transport
            self.node = node
            return ready
        except BaseException as error:
            self._cleanup_after_error(error)
            raise

    def verify(self, sock=None, *, deadline=None):
        launch = self._launch
        _check(launch is not None and self.transport is not None)
        launch.verify(sock, deadline=deadline)

    def _finish_launch(self):
        self.transport = self.node = None
        self.returncode, launcher = self._launch.close(time.monotonic() + _CLEANUP_SECONDS)
        self._launch = None
        return launcher

    def close(self):
        if self._launch is not None:
            launcher = self._finish_launch()
            if self.returncode != 0 or launcher != 0:
                raise LocalServerExit(self.returncode, launcher)

    def _cleanup_after_error(self, error):
        if isinstance(error, LowRamRefusal):
            # Only a clean exit permits the adapter to turn this into a
            # pause. Otherwise propagate the close failure with its cause.
            self.close()
            return
        try:
            self.close()
        except LocalServerExit as failure:
            error.add_note(str(failure))
        except Exception:
            error.add_note("local server tree exit not confirmed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            self.close()
        elif self._launch is not None and self._launch.active:
            # start() has already spent its cleanup allowance on failure.
            self._cleanup_after_error(exc)
