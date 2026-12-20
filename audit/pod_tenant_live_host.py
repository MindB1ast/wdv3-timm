"""One diagnostic claim of an already running, independently watched rental.

Use python -m audit.pod_tenant_live_host --help. Obtain the current host pin
out of band. The dedicated client key must match the quoted provider key ID.
No install, input data, persistent writes or launch permission.
"""
import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import inspect
import json
import logging
from pathlib import Path
import re
import secrets
import time

from . import pod_tenant_probe as probe, remote_ssh as ssh
from .pod_tenant_attestation import _ram
from .remote_cohort_session import stopped
from .remote_rental import GPU, Plan, Rental, STOP_MARGIN, digest

SECONDS = 45
SMOKE_SECONDS = 80
REPLY = 4096
FLAGS = ("user_matches", "unprivileged", "python311", "gpu_control", "gpu_zero",
         "volume_mount", "volume_marker", "writable", "boot_id", "loopback_bind", "probe_sent")
NUMBERS = ("uid", "gid", "python_major", "python_minor", "mode", "free_disk", "free_ram")
TOOLS = ("uv", "venv", "useradd", "user_db_writable", "can_set_uid_gid")
CHILD_ERRORS = ("no_interpreter", "torch_missing", "interpreter_error", "import_failed", "invalid_reply", "timeout")
CUDA_CHILD = r"""
import json, sys
from pathlib import Path

version = "python%d.%d" % sys.version_info[:2]
for prefix in (Path(sys.executable).parent.parent, Path(sys.base_prefix), Path("/usr/local"), Path("/usr")):
    for suffix in (version + "/site-packages", version + "/dist-packages", "python3/dist-packages"):
        path = prefix / "lib" / suffix
        if (path.is_dir() and path.resolve() == path and str(path) not in sys.path
                and all(p.stat().st_uid == 0 and not p.stat().st_mode & 0o022 for p in (path, *path.parents))):
            sys.path.append(str(path))
try:
    import torch
except ModuleNotFoundError as exc:
    sys.exit(3 if exc.name == "torch" else 4)
except Exception:
    sys.exit(4)
out = dict(torch_version=torch.__version__, cuda_version=torch.version.cuda,
           rtx3060=None, vram_total=None, vram_free=None, synchronized=False, exact=False)
try:
    name = torch.cuda.get_device_name(0)
    out["rtx3060"] = name in ("NVIDIA GeForce RTX 3060", "GeForce RTX 3060")
    free, total = torch.cuda.mem_get_info(0)
    out.update(vram_free=free, vram_total=total)
    with torch.inference_mode():
        a = torch.tensor([[1., 2.], [3., 4.]], device="cuda:0", dtype=torch.float32)
        b = torch.tensor([[5., 6.], [7., 8.]], device="cuda:0", dtype=torch.float32)
        c = torch.mm(a, b)
        torch.cuda.synchronize(0)
        out["synchronized"] = True
        out["exact"] = c.is_cuda and c.device.index == 0 and c.tolist() == [[19., 22.], [43., 50.]]
except Exception:
    pass
print(json.dumps(out), flush=True)
"""


def require(ok):
    if not ok:
        raise ValueError


def _smoke():
    import os
    import select
    import subprocess

    folders = ("/opt/conda/bin", "/opt/venv/bin", "/usr/local/bin", "/venv/bin",
               "/opt/pytorch/bin", "/usr/bin")
    libs = ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu")
    env = dict(PATH="/usr/bin:/bin", LD_LIBRARY_PATH=":".join(libs),
               CUDA_CACHE_DISABLE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    end = time.monotonic() + 40
    seen = set()
    fallback = None
    failures = set()
    for folder in folders:
        for name in ("python", "python3", "python3.11"):
            path = Path(folder) / name
            left = end - time.monotonic()
            if left <= 0:
                return {"error": "timeout"}
            try:
                if not path.is_file() or not os.access(path, os.X_OK):
                    continue
                real = path.resolve(strict=True)
                # Preserve the venv entry point even when it links to system Python.
                if (folder, real) in seen or any(p.stat().st_uid or p.stat().st_mode & 0o022
                                                 for p in (real, *real.parents, *path.parents)):
                    continue
                seen.add((folder, real))
                with subprocess.Popen([str(path), "-ISB", "-c", CUDA_CHILD], cwd="/", env=env,
                                      stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, bufsize=0) as child:
                    raw = bytearray()
                    try:
                        while len(raw) <= 1024:
                            if not select.select([child.stdout], [], [], max(0, end - time.monotonic()))[0]:
                                return {"error": "timeout"}
                            block = child.stdout.read(1025 - len(raw))
                            if not block:
                                break
                            raw.extend(block)
                        if len(raw) > 1024:
                            failures.add("invalid_reply")
                            continue
                        code = child.wait(timeout=max(0, end - time.monotonic()))
                        if code:
                            reason = {3: "torch_missing", 4: "import_failed"}.get(code, "invalid_reply")
                            failures.add(reason)
                            continue
                    finally:
                        if child.poll() is None:
                            child.kill()
                    result = cuda_summary(json.loads(raw.decode("ascii")))
                    if result["cuda_version"]:
                        return result
                    fallback = result
            except subprocess.TimeoutExpired:
                return {"error": "timeout"}
            except (ValueError, RecursionError):
                failures.add("invalid_reply")
            except (OSError, RuntimeError):
                failures.add("interpreter_error")
    if failures:
        return {"error": max(failures, key=CHILD_ERRORS.index)}
    return fallback or {"error": "no_interpreter"}


def _linux(user, volume, smoke):
    """Runs only in the tenant, with isolated Python and no site initialization."""
    import os
    import pwd
    import stat
    import sys
    import importlib.util
    import shutil

    require(sys.platform == "linux")
    uid, gid = os.getuid(), os.getgid()
    status = Path("/proc/self/status").read_text("ascii")
    caps = re.findall(r"^Cap(?:Eff|Prm|Amb|Inh):\s*([0-9a-fA-F]+)$", status, re.M)
    safe = (uid > 0 and gid > 0 and 0 not in os.getgroups() and os.getresuid() == (uid,) * 3
            and os.getresgid() == (gid,) * 3 and len(caps) == 4 and not any(int(c, 16) for c in caps))
    path = Path(volume)
    fs = directory(path)
    mounted = fs["directory"] is True and path.is_mount() and path.stat().st_uid == 0
    marker = False
    if mounted:
        try:
            info = (path / ".wdv3-volume").lstat()
            marker = (stat.S_ISREG(info.st_mode) and info.st_uid == 0 and info.st_nlink == 1
                      and not info.st_mode & 0o222 and 0 < info.st_size <= 66)
        except OSError:
            pass
    try:
        ram = _ram()
    except (OSError, ValueError):
        ram = None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text("ascii").strip().replace("-", "")
        boot_ok = bool(re.fullmatch("[0-9a-f]{32}", boot))
    except OSError:
        boot_ok = False
    gpu = cuda()
    report = dict(uid=uid, gid=gid, user_matches=pwd.getpwuid(uid).pw_name == user, unprivileged=safe,
                  python_major=sys.version_info.major, python_minor=sys.version_info.minor,
                  python311=os.access("/usr/bin/python3.11", os.X_OK),
                  gpu_control=gpu["control_node"], gpu_zero=gpu["device_zero"],
                  volume_mount=mounted, volume_marker=marker, boot_id=boot_ok,
                  mode=int(fs["mode"], 8) if "mode" in fs else None,
                  writable=fs.get("access_wx") and not fs["readonly"],
                  free_disk=fs.get("available_bytes"), free_ram=ram)
    if smoke:
        effective = re.search(r"^CapEff:\s*([0-9a-fA-F]+)$", status, re.M)
        report.update(uv=shutil.which("uv", path="/usr/local/bin:/usr/bin:/opt/conda/bin:/opt/venv/bin:/venv/bin") is not None,
                      venv=importlib.util.find_spec("venv") is not None,
                      useradd=os.access("/usr/sbin/useradd", os.X_OK),
                      user_db_writable=all(os.access(p, os.W_OK) for p in ("/etc", "/etc/passwd", "/etc/group", "/etc/shadow")),
                      can_set_uid_gid=bool(effective and int(effective[1], 16) & 0xc0 == 0xc0))
    result = listen(report, lambda challenge: print(challenge["sha256"], end="", flush=True))
    if not result["loopback_bind"]:
        print("0" * 64, end="")
    print(json.dumps(result), flush=True)
    if smoke and result["probe_sent"]:
        print(json.dumps(_smoke()), flush=True)


def diagnostic_source(user, volume, smoke=False):
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}", user)
            and len(volume) <= 256 and re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", volume))
    source = "import hashlib,json,os,re,secrets,socket,stat,time\nfrom pathlib import Path\n"
    source += f"ADDRESS={probe.ADDRESS!r}\nTTL={probe.TTL}\nUNKNOWN=None\n"
    for fn in (require, _ram, probe.directory, probe.cuda, probe.listen, _linux):
        source += inspect.getsource(fn) + "\n"
    if smoke:
        source += f"CUDA_CHILD={CUDA_CHILD!r}\nCHILD_ERRORS={CHILD_ERRORS!r}\n"
        source += inspect.getsource(cuda_summary) + "\n" + inspect.getsource(_smoke) + "\n"
    else:
        source += "_smoke=None\n"
    return source + f"_linux({user!r},{volume!r},{smoke!r})"


def command(user, volume, smoke=False):
    source = diagnostic_source(user, volume, smoke)
    return "/usr/bin/env -i PATH=/usr/bin:/bin " + ssh.command(source).replace("python3 -I -B", "python3 -ISB", 1)


def summary(raw, smoke=False):
    data = json.loads(raw.decode("ascii"))
    flags = FLAGS + TOOLS if smoke else FLAGS
    require(type(data) is dict and data.keys() == set(flags + NUMBERS))
    for key in flags:
        require(type(data[key]) is bool or (key in ("gpu_control", "gpu_zero", "writable")
                                             and data[key] is None))
    for key in NUMBERS:
        value = data[key]
        require((type(value) is int and 0 <= value < 2**64)
                or (key in ("mode", "free_disk", "free_ram") and value is None))
    return data


def cuda_summary(data):
    require(type(data) is dict and data.keys() == {"torch_version", "cuda_version", "rtx3060",
                                                   "vram_total", "vram_free", "synchronized", "exact"})
    for key in ("torch_version", "cuda_version"):
        value = data[key]
        require(value is None or (type(value) is str and len(value) <= 40 and
                re.fullmatch(r"\d{1,3}\.\d{1,3}(?:\.\d{1,4})?(?:a0)?(?:\+(?:cu\d{2,4}|cpu|[a-f0-9]{7,12}))?", value, re.ASCII)))
    for key in ("vram_total", "vram_free"):
        value = data[key]
        require(value is None or (type(value) is int and 0 <= value < 2**50))
    require(type(data["synchronized"]) is bool and type(data["exact"]) is bool
            and (data["rtx3060"] is None or type(data["rtx3060"]) is bool))
    return data


def record_cuda(raw, report):
    reply = json.loads(raw.decode("ascii"))
    if type(reply) is dict and reply.keys() == {"error"} and reply["error"] in CHILD_ERRORS:
        report["cuda_error"] = reply["error"]
        raise ValueError
    cuda = report["cuda_smoke"] = cuda_summary(reply)
    if not cuda["cuda_version"] or cuda["rtx3060"] is None or cuda["vram_total"] is None:
        report["cuda_error"] = "cuda_failed"
    elif not cuda["rtx3060"]:
        report["cuda_error"] = "gpu_mismatch"
    elif (not cuda["torch_version"] or not cuda["vram_total"] or cuda["vram_free"] is None
          or cuda["vram_free"] > cuda["vram_total"]):
        report["cuda_error"] = "invalid_reply"
    elif not cuda["exact"] or not cuda["synchronized"]:
        report["cuda_error"] = "operation_failed"
    else:
        report.pop("cuda_error", None)
        return
    raise ValueError


async def exchange(conn, cmd, check, report):
    check()
    async with conn.create_process(cmd, encoding=None, window=REPLY, max_pktsize=REPLY) as proc:
        proc.stdin.write_eof()
        pin = await proc.stdout.readexactly(64)
        require(re.fullmatch(b"[0-9a-f]{64}", pin))
        verified = report["ssh_direct_tcpip"] = False
        if pin != b"0" * 64:
            check()
            try:
                async with asyncio.timeout(probe.TTL):
                    reader, writer = await conn.open_connection(*probe.ADDRESS, encoding=None, window=REPLY)
                    try:
                        token = await reader.readexactly(32)
                        verified = (secrets.compare_digest(hashlib.sha256(token).hexdigest().encode(), pin)
                                    and not await reader.read(1))
                    finally:
                        writer.close()
            except Exception:
                # The listener can still return its bounded snapshot after accept times out.
                # Never expose channel errors or retry the connection.
                verified = False
            check()
        raw = bytearray()
        smoke = "cuda_smoke" in report
        data = None
        while chunk := await proc.stdout.read(REPLY - len(raw)):
            raw.extend(chunk)
            require(len(raw) < REPLY)
            if smoke and data is None and b"\n" in raw:
                line, _, raw = raw.partition(b"\n")
                data = summary(line, True)
                report.update(diagnostics=data, ssh_direct_tcpip=verified)
                report["cuda_error"] = "invalid_reply" if data["probe_sent"] else "probe_not_sent"
                check()
        if smoke:
            require(data is not None and data["probe_sent"])
            record_cuda(raw, report)
        else:
            data = summary(raw)
            report.update(diagnostics=data, ssh_direct_tcpip=verified)
        require(not await proc.stderr.read(1))
        await proc.wait_closed()
        require(proc.exit_status == 0)
        require(verified and data["loopback_bind"] and data["probe_sent"] and data["user_matches"])
        check()


async def diagnose(rental, initial, args, report, now):
    if args.cuda_smoke:
        report.update(cuda_smoke=None, cuda_error="no_report")
    plan = Plan(**initial["quote"]["plan"])
    require(plan.offer_id == args.offer and plan.ssh_key_id == args.ssh_key_id and plan.download_bytes >= 4 * REPLY
            and re.fullmatch(r"SHA256:[A-Za-z0-9+/]{43}", args.fingerprint))
    key = str(ssh.regular(args.key))
    binding = dict(instance_id=args.node, **{k: initial[k] for k in ("generation", "session", "deadline")})
    seconds = SMOKE_SECONDS if args.cuda_smoke else SECONDS
    rental.installation_limits(binding, 1, seconds)
    node = rental.own(initial.copy())
    addr = node["ssh"]
    require(node["id"] == args.node and addr["ready"] is True and rental.compatible(initial, node))
    endpoint = addr["host"], addr["port"], addr.get("user", addr.get("username"))
    require(rental.destination(*endpoint) == binding)
    target = dict(binding, host=endpoint[0], port=endpoint[1], user=endpoint[2],
                  fingerprint=args.fingerprint, host_key_algorithm=args.host_key_algorithm)
    cmd = command(target["user"], args.volume, args.cuda_smoke)
    size = len(cmd.encode("ascii"))
    limits = rental.installation_limits(binding, size, seconds)
    require(limits["quote_sha256"] == digest(initial["quote"]) and limits["reserved_before"] == 0)
    end = min(limits["prepare_deadline"], now() + seconds)

    def check():
        with rental._supervised() as current:
            rental._destination_binding(current)
            require(Rental._binding(current) == Rental._binding(initial)
                    and all(current[k] == initial[k] for k in ("quote", "deadline", "since"))
                    and now() < end and not rental._stop_reason(current, now()))

    check()
    async with asyncio.timeout(end - now()):
        async with ssh.pinned_connection(target, key) as conn:
            require(rental.destination(*endpoint) == binding)
            rental.installation_limits(binding, size, seconds, reserve=limits)
            report.update(upload_reserved=size, download_limit=4 * REPLY)
            await exchange(conn, cmd, check, report)
    check()


def run(rental, args):
    report = dict(success=False, stopped=False, billing_verified=False, stage="identity",
                  linux_prepare_authorized=False)
    wall, start = time.time(), time.monotonic()

    def now():
        return max(time.time(), wall + (time.monotonic() - start))

    with rental.locked() as initial:
        binding = Rental._binding(initial)
        require(all(binding) and initial["id"] == args.node and args.node != args.offer
                and initial["quote"]["plan"]["offer_id"] == args.offer
                and initial["session"] == args.session and re.fullmatch("[0-9a-f]{32}", args.session))
    with ExitStack() as locks:
        claimed = False
        cutoff = initial["deadline"] - STOP_MARGIN
        report["stage"] = "guard"
        try:
            with rental.guard(expected=binding, series_locks=locks) as node:
                claimed = True
                try:
                    require(node == args.node)
                    report["stage"] = "diagnostics"
                    runner = locks.enter_context(asyncio.Runner())
                    try:
                        runner.run(diagnose(rental, initial, args, report, now))
                    except TimeoutError:
                        if report.get("cuda_error") == "invalid_reply" and report["cuda_smoke"] is None:
                            report["cuda_error"] = "timeout"
                        raise
                    report["stage"] = "stop"
                finally:
                    cutoff = min(cutoff, now() + initial["quote"]["plan"]["stop_s"])
            report["stage"] = "billing"
        except BaseException:
            report["failed_at"] = report["stage"]
        finally:
            try:
                if not claimed:
                    with rental.locked() as current:
                        require(current.get("claimed") != args.session)
                snapshot = dict(initial, deadline=min(cutoff, time.time() + (cutoff - now())))
                report.update(stopped(rental, snapshot))
                require(now() < cutoff and report["stopped"] and report["billing_verified"]
                        and report["cost_kop"] - initial["initial_cost"] <= initial["quote"]["plan"]["budget_kop"])
                if "failed_at" not in report:
                    report.update(success=True, stage="complete")
            except BaseException:
                report["stop_or_billing_error"] = True
    return report


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--offer", required=True, help="Approved offer ID from quote.plan")
    parser.add_argument("--node", required=True, help="Current instance ID assigned by the provider")
    for name in ("session", "ssh-key-id", "fingerprint", "volume"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--cuda-smoke", action="store_true", help="Also require an exact synchronized torch.mm on RTX 3060")
    parser.add_argument("--host-key-algorithm", choices=ssh.HOST_KEY_ALGS, default=ssh.DEFAULT_HOST_KEY)
    args = parser.parse_args()
    try:
        report = run(Rental(GPU()), args)
    except BaseException:
        report = dict(success=False, stopped=False, billing_verified=False, stage="unconfirmed")
    print(json.dumps(report, sort_keys=True))
    return int(not report["success"])


if __name__ == "__main__":
    raise SystemExit(main())
