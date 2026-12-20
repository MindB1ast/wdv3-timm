"""Single-use Stop worker. Never queue a provider write in a read executor."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Timer
from time import monotonic

from manager.locking import locked


def barrier(path, *, worker=False):
    # The worker must keep its own lock even if its controller dies.
    path = path.resolve()
    return locked(path.with_name(path.name + (".dispatch.lock" if worker else ".stop.lock")))


def _left(end):
    left = end - monotonic()
    if left <= 0:
        raise TimeoutError("Stop expired")
    return left


def dispatch(path, binding, attempt, end):
    _run([str(path.resolve()), binding, attempt, end], end, read=False)


def observe(args, end):
    return _run([None, args, None, end], end, read=True)


def _run(payload, end, *, read):
    # Bypass the Windows venv launcher: kill must target the interpreter
    # doing the write, never a forwarding process. Worker uses stdlib only.
    python = sys._base_executable if os.name == "nt" else sys.executable
    keys = ("GPUNZ_API_KEY", "SYSTEMROOT", "WINDIR") if os.name == "nt" else ("GPUNZ_API_KEY",)
    env = {k: os.environ[k] for k in keys if k in os.environ}
    if os.name == "nt" and not read:
        # remote_rental computes its unused default JOURNAL via Path.home().
        env["USERPROFILE"] = str(Path(payload[0]).parent)
    env["WDV3_STOP"] = json.dumps(payload)
    command = [python, "-I", "-S", "-B", "-c",
               "import sys; sys.path.insert(0, '.'); from audit.remote_rental_stop import _main; _main()"]
    _left(end)
    child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if read else subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    try:
        if read:
            data, _ = child.communicate(timeout=_left(end))
            code = child.returncode
        else:
            code = child.wait(timeout=_left(end))
        _left(end)
        if code != 0:
            raise OSError("Stop worker failed")
        if read:
            value = json.loads(data)
            _left(end)
            return value
    except subprocess.TimeoutExpired:
        raise TimeoutError("Stop expired") from None
    finally:
        running = child.poll() is None
        if running:
            child.kill()
        if read and not child.stdout.closed:
            # Finish the pipe reader too (communicate uses a thread on Windows).
            child.communicate(timeout=1)
        elif running:
            child.wait(timeout=1)


def _main():
    path, binding, attempt, end = json.loads(os.environ.pop("WDV3_STOP"))
    # Independent fuse for controller crashes, including a stalled DNS lookup.
    fuse = Timer(_left(end), os._exit, args=(2,))
    fuse.daemon = True
    fuse.start()
    from .remote_rental_gpu import GPU, identifier, request

    def fresh():
        _left(end)

    if path is None:
        args = binding
        if len(args) != 1 or not (args[0] == "/api/v1/me" or args[0].startswith("/api/v1/instances")):
            raise ValueError("Invalid Stop read")
        result = request(*args, timeout=min(8, _left(end)), before_send=fresh)
        sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode())
        return

    from .remote_rental import Rental

    rental = Rental(GPU(), Path(path))

    def verify():
        with rental.locked() as current:
            if (list(rental._binding(current)) != binding or current.get("stop_tries") != attempt
                    or current.get("pending") != "stop" or current["status"] != "unknown"):
                raise ValueError("Stale Stop")
        fresh()

    with barrier(rental.path, worker=True):
        verify()
        account = request("/api/v1/me", timeout=min(8, _left(end)), before_send=fresh)
        if identifier(account["id"]) != binding[0]:
            raise ValueError("Stop account changed")
        verify()

        def send(path, body):
            return request(path, body, timeout=min(8, _left(end)), before_send=verify)

        GPU(send).action("stop", binding[-1])
