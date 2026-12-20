"""One-shot SSH receiver for the offline cu126 installation smoke test only."""

import inspect
import json
import re
import shlex
from textwrap import indent


RAM_ACK = b"WDV3-RAM-OK-v1\n"


def _memory_gate(available, output):
    """Run after dropping privileges. No paths or exception text on the wire."""
    import json
    from pathlib import Path
    import re

    error = "meminfo"
    try:
        rows = Path("/proc/meminfo").read_text("ascii").splitlines()
        line, = [row for row in rows if row.startswith("MemAvailable:")]
        host = int(re.fullmatch(r"MemAvailable:\s+([0-9]+)\s+kB", line)[1]) * 1024
        error = "cgroup"
        free = available(host)
        if type(free) is not int or not 0 <= free <= host:
            raise ValueError
    except PermissionError:
        error = "denied"
    except FileNotFoundError:
        error = "missing"
    except OSError:
        error = "io"
    except ValueError as exc:
        if error == "cgroup":
            if exc.args == ("cgroup_unbounded",):
                error = "unbounded"
            elif exc.args == ("cgroup_invalid",):
                error = "invalid"
    except Exception:
        pass
    else:
        if free >= (2 << 30) + (768 << 20):
            output.write(RAM_ACK)
            output.flush()
            return None
        error = "low"

    details = dict(error=error, cgroup="unknown", membership=False, limit=False, usage=False)
    try:
        rows = Path("/proc/self/cgroup").read_text("ascii").splitlines()
        details["membership"] = True
        root = Path("/sys/fs/cgroup")
        legacy = next((r for r in rows if "memory" in r.split(":")[1].split(",")), None)
        if legacy:
            details["cgroup"] = "v1"
            root = root / "memory"
            row, cap, usage = legacy, "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            row = next(r for r in rows if r.startswith("0::"))
            details["cgroup"] = "v2"
            cap, usage = "memory.max", "memory.current"
        relative = Path(row.split(":", 2)[2].lstrip("/"))
        if ".." not in relative.parts and not relative.is_absolute():
            details["limit"] = (root / relative / cap).is_file()
            details["usage"] = (root / relative / usage).is_file()
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    stage = "memory_low" if error == "low" else "memory_unknown"
    response = dict(success=False, stage=stage, memory=details)
    return json.dumps(response) + "\n"


def _memory_source():
    from wdv3_server.runtime import cgroup_available

    # Keep even the pathlib import behind the UID drop in the remote interpreter.
    return (f"RAM_ACK = {RAM_ACK!r}\n" + inspect.getsource(_memory_gate)
            + "\ndef _ram(output):\n"
              "    from pathlib import Path\n"
            + indent(inspect.getsource(cgroup_available), "    ")
            + "\n    return _memory_gate(cgroup_available, output)\n")


def _receive(expected, installer, sizes, seconds, extra=None):
    import os
    import sys

    stage = "privileges"
    reply = None
    try:
        os.chdir("/")
        os.umask(0o077)
        if os.geteuid() == 0:
            os.setgroups([])
            os.setresgid(65534, 65534, 65534)
            os.setresuid(65534, 65534, 65534)
            if os.getgroups() or os.getresuid() != (65534,) * 3 or os.getresgid() != (65534,) * 3:
                raise PermissionError

        import ctypes
        import hashlib
        import json
        from pathlib import Path
        import re
        import select
        import shutil
        import signal
        import stat
        import subprocess
        import tempfile
        import time

        def check(ok):
            if not ok:
                raise ValueError

        # PR_SET_NO_NEW_PRIVS also prevents gaining file capabilities at exec.
        check(ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) == 0)
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        check(os.getresuid() == (os.getuid(),) * 3 and os.getuid() != 0
              and os.getresgid() == (os.getgid(),) * 3 and os.getgid() != 0
              and 0 not in os.getgroups() and status["NoNewPrivs"].strip() == "1"
              and all(int(status[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapInh", "CapAmb"))
              and not any(os.access("/root", mode) for mode in (os.R_OK, os.W_OK, os.X_OK)))

        deadline = time.monotonic() + seconds
        cancelled = False

        def cancel(*_):
            nonlocal cancelled
            cancelled = True

        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, cancel)

        def remaining():
            left = deadline - time.monotonic()
            if left <= 0 or cancelled:
                raise TimeoutError
            return min(left, 0.25)

        def read(size):
            while not select.select([0], [], [], remaining())[0]:
                pass
            return os.read(0, size)

        def unique(pairs):
            result = dict(pairs)
            check(len(result) == len(pairs))
            return result

        def copy_file(path, count):
            sha = hashlib.sha256()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dst:
                while count:
                    chunk = read(min(count, 1 << 20))
                    check(chunk)
                    sha.update(chunk)
                    dst.write(chunk)
                    count -= len(chunk)
            return sha.hexdigest()

        def receive(pack):
            nonlocal stage
            stage = "stream"
            hashes = {name: copy_file(pack / name, count) for name, count in sorted(sizes.items())}
            additional = {name: copy_file(root / name, count)
                          for name, (count, _) in sorted(extra.items())}
            check(not read(1))
            stage = "integrity"
            check(all(additional[name] == pin for name, (_, pin) in extra.items()))
            check(hashes.pop("manifest.json") == expected and hashes["install.py"] == installer)
            data = json.loads((pack / "manifest.json").read_text("utf-8"), object_pairs_hook=unique)
            check(data.keys() == {"schema", "release_sha256", "files"}
                  and data["schema"] == "wdv3-python-cu126-v1"
                  and re.fullmatch("[0-9a-f]{64}", data["release_sha256"])
                  and data["files"] == hashes)
            return data["release_sha256"]

        def run(args, *, model=False):
            nonlocal stage
            env = {"HOME": str(root), "TMPDIR": str(root), "PATH": "/usr/bin:/bin",
                   "LANG": "C.UTF-8", "HF_HUB_OFFLINE": "1", "PIP_NO_INDEX": "1"}
            remaining()
            with tempfile.TemporaryFile(dir=root) as out, tempfile.TemporaryFile(dir=root) as err:
                child = subprocess.Popen(args, cwd=root, env=env, start_new_session=True,
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                try:
                    # Keep the leader unreaped until its group has been stopped.
                    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
                    while not os.waitid(os.P_PID, child.pid, flags):
                        time.sleep(remaining())
                finally:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=5)
                remaining()
                if model:
                    out.seek(0)
                    raw = out.read(4097)
                    check(len(raw) <= 4096 and raw.endswith(b"\n") and raw.count(b"\n") == 1)
                    result = json.loads(raw.decode("ascii"), object_pairs_hook=unique)
                    check(type(result["success"]) is bool and type(result["stage"]) is str
                          and (not result["success"] or child.returncode == 0))
                    return result
                if child.returncode:
                    err.seek(max(0, err.tell() - 16384))
                    if any(line.startswith((b"RuntimeError: CUDA", b"torch.AcceleratorError: CUDA"))
                           for line in err.read().splitlines()):
                        stage = "cuda"
                    raise ValueError
                stage = "receipt"
                out.seek(max(0, out.tell() - 4096))
                return json.loads(out.read().splitlines()[-1], object_pairs_hook=unique)

        if extra is None:
            extra = {}
        stage = "storage"
        # Incoming pack, installer staging copy, expanded runtime (~6.1 GiB) and slack.
        required = 2 * sum(sizes.values()) + (10 << 30)
        required += sum(count for count, _ in extra.values())
        for parent in map(Path, ("/tmp", "/var/tmp")):
            try:
                info = parent.lstat()
                fs = os.statvfs(parent)
                if (parent.resolve(strict=True) != parent or info.st_uid != 0
                        or not stat.S_ISDIR(info.st_mode) or not info.st_mode & stat.S_ISVTX
                        or fs.f_flag & (os.ST_NOEXEC | os.ST_RDONLY)
                        or fs.f_bavail * fs.f_frsize < required):
                    continue
                root = Path(tempfile.mkdtemp(dir=parent, prefix="wdv3-smoke-"))
                break
            except OSError:
                continue
        else:
            raise ValueError

        def execute():
            nonlocal stage
            info = root.lstat()
            check(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)
            check(stat.S_ISDIR(info.st_mode) and os.access(root, os.R_OK | os.W_OK | os.X_OK))
            if extra:
                remaining()
                refusal = _ram(sys.stdout.buffer)
                if refusal is not None:
                    return refusal
            release = receive(root / "pack")
            stage = "install"
            receipt = run(["/usr/bin/python3", "-ISB", "pack/install.py", "--manifest-sha256",
                           expected, "--output", str(root / "runtime"), "--cuda-smoke"])
            check(receipt == {"release_sha256": release, "imports": "passed",
                              "cuda_smoke": "passed"})
            if extra:
                stage = "probe"
                probe = run([root / "runtime/venv/bin/python", "-IB", root / "probe.py",
                             "--app", root / "app", "--models", root / "models",
                             "--work", root / "work"], model=True)
                result = {"success": probe["success"], "stage": "passed" if probe["success"] else "probe",
                          "probe": probe}
                encoded = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
                check(len(encoded) <= 8192)
                return encoded

        try:
            encoded = execute()
        finally:
            previous, stage = stage, "cleanup"
            shutil.rmtree(root)
            stage = previous
        remaining()
        if extra:
            reply = encoded
        else:
            stage = "passed"
    except TimeoutError:
        stage = "timeout"
    except Exception:
        pass
    sys.stdout.write(reply or '{"success":%s,"stage":"%s"}\n' % (
        "true" if stage == "passed" else "false", stage))


def _extra_files(extra):
    if type(extra) is not dict or not 3 <= len(extra) <= 1024:
        raise ValueError("invalid model files")
    files = {}
    for name, entry in extra.items():
        if not (type(name) is str and len(name) <= 512
                and (name == "probe.py" or re.fullmatch(
                    r"(?:app|models)(?:/[A-Za-z0-9_][A-Za-z0-9_+.-]{0,254}){1,16}", name))
                and type(entry) is tuple and len(entry) == 2
                and type(entry[0]) is int and 0 <= entry[0] <= 8 << 30
                and (entry[0] or name.startswith("app/"))
                and type(entry[1]) is str and re.fullmatch("[0-9a-fA-F]{64}", entry[1])):
            raise ValueError("invalid model file")
        files[name] = (entry[0], entry[1].lower())
    if ({name.split("/")[0] for name in files} != {"app", "models", "probe.py"}
            or sum(size for size, _ in files.values()) > 16 << 30
            or any(name[:i] in files for name in files for i, c in enumerate(name) if c == "/")):
        raise ValueError("invalid model layout")
    return files


def command(manifest_sha256, install_sha256, sizes, seconds, *, extra=None) -> str:
    """Concatenate sorted pack files, then sorted extra files, then EOF."""
    base = {"manifest.json", "install.py", "requirements-cuda.lock", "python.tar.gz"}
    if not (all(type(h) is str and re.fullmatch("[0-9a-fA-F]{64}", h)
                for h in (manifest_sha256, install_sha256))
            and type(seconds) is int and 0 < seconds <= 86400
            and type(sizes) is dict and len(sizes) == 76 and base <= sizes.keys()
            and all(type(k) is str and (k in base or re.fullmatch(
                r"wheels/[A-Za-z0-9][A-Za-z0-9_.+-]{0,250}\.whl", k))
                    and type(v) is int and 0 < v <= 2**31 for k, v in sizes.items())
            and sizes["manifest.json"] <= 1 << 20 and sum(sizes.values()) <= 4 << 30):
        raise ValueError("invalid smoke parameters")
    args = (manifest_sha256.lower(), install_sha256.lower(), sizes, seconds)
    source = ""
    if extra is not None:
        args += (_extra_files(extra),)
        source = _memory_source()
    source += inspect.getsource(_receive) + f"\n_receive{args!r}"
    cmd = "exec /usr/bin/env -i PATH=/usr/bin:/bin /usr/bin/python3 -ISB -c " + shlex.quote(source)
    if len(cmd.encode("utf-8")) >= 100 * 1024:
        raise ValueError("smoke command too long")
    return cmd


_FAILURES = {"privileges", "storage", "stream", "integrity", "install", "cuda",
             "receipt", "cleanup", "timeout"}


def _response(raw, limit):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError
        return obj

    if type(raw) is bytes and len(raw) <= limit and raw.endswith(b"\n") and raw.count(b"\n") == 1:
        try:
            data = json.loads(raw.decode("ascii"), object_pairs_hook=unique)
            if (type(data) is dict and type(data.get("stage")) is str
                    and data.get("success") is (data["stage"] == "passed")):
                return data
        except (ValueError, RecursionError):
            pass
    raise ValueError("invalid smoke response")


def summary(raw: bytes) -> dict:
    """Accept only a single consistent terminal status; never echo remote data."""
    data = _response(raw, 4096)
    if data.keys() == {"success", "stage"} and data["stage"] in _FAILURES | {"passed"}:
        return data
    raise ValueError("invalid smoke response")


def model_summary(raw: bytes) -> dict:
    """Only the Manager's closed probe validator can confirm model success."""
    data = _response(raw, 8192)
    if data.keys() == {"success", "stage", "memory"} and data["stage"] in ("memory_low", "memory_unknown"):
        info = data["memory"]
        if (type(info) is dict and info.keys() == {"error", "cgroup", "membership", "limit", "usage"}
                and info["cgroup"] in ("unknown", "v1", "v2")
                and all(type(info[k]) is bool for k in ("membership", "limit", "usage"))
                and info["error"] in ("low", "meminfo", "cgroup", "denied", "missing", "io",
                                      "unbounded", "invalid")
                and (info["error"] == "low") == (data["stage"] == "memory_low")):
            return data
    if data.keys() == {"success", "stage"} and data["stage"] in _FAILURES | {"probe"}:
        return data
    if (data.keys() == {"success", "stage", "probe"} and data["stage"] in {"passed", "probe"}
            and type(data["probe"]) is dict and data["probe"].get("success") is data["success"]
            and type(data["probe"].get("stage")) is str):
        try:
            nested = (json.dumps(data["probe"], separators=(",", ":"), allow_nan=False) + "\n").encode()
            if len(nested) <= 4096:
                from audit.pod_model_probe import summary as validate

                probe = validate(nested)
                if probe["success"] is data["success"]:
                    return {"success": data["success"], "stage": data["stage"], "probe": probe}
        except (ValueError, TypeError, KeyError, RecursionError):
            pass
    raise ValueError("invalid model response")
