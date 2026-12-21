"""Standalone WD ViT Full smoke test for the published Linux CUDA image."""

import csv
import hashlib
import http.client
import io
from itertools import chain
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


MODEL = "wd-vit-v3"
CLASSES = 10861
TORCH = "2.7.1+cu126"
CUDA = "12.6"
PREFIX = "WDV3_AUTOTEST_V1 "
HUB = "huggingface.co"
REPO = "SmilingWolf/wd-vit-tagger-v3"
REVISION = "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f"
CDNS = frozenset({
    "us.aws.cdn.hf.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co", "cas-bridge.xethub.hf.co",
})
PINS = {
    "config.json": (684, "038b25b517e0511475195bd1a45a19710929a3f2afa8f96d002ee28e1115dc1f"),
    "selected_tags.csv": (308468, "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"),
    "model.safetensors": (378417260, "ee78db0cd9f1c7e01578cc89661a10c73675d60c30e235e505c391f57ea4d4e5"),
}
TMP = Path("/tmp")
CLAIM = ".wdv3-autotest-v1-attempted"
CUDA_CONTROL = Path("/dev/nvidiactl")
CUDA_TIMEOUT = 240
CI_TIMEOUT = 690  # Leave time for cleanup under the 12-minute CI wrapper.
MIB = 1 << 20
RESERVE = 768 * MIB
STAGES = frozenset({
    "arguments", "runtime", "already_attempted", "disk", "memory", "device",
    "download", "redirect", "size", "sha256", "timeout", "model", "forward",
    "worker", "stopped",
})


class Refused(Exception):
    """Failure with a fixed, public stage code."""


class Stopped(BaseException):
    """SIGTERM was received by the supervising process."""


def require(condition, stage):
    if not condition:
        raise Refused(stage)


def failure(stage):
    return {"ok": False, "stage": stage if stage in STAGES else "worker"}


def compact(result):
    return json.dumps(result, separators=(",", ":"), allow_nan=False)


def claim_attempt():
    # Never remove the claim. An interrupted or failed attempt consumes it too.
    try:
        with (TMP / CLAIM).open("xb"):
            pass
    except FileExistsError:
        raise Refused("already_attempted") from None
    except OSError:
        raise Refused("disk") from None


def available_ram(proc=Path("/proc/self"), meminfo=Path("/proc/meminfo")):
    """Use host availability and all visible memory cgroup ceilings."""
    host, = re.findall(r"^MemAvailable:\s+([0-9]+) kB$", meminfo.read_text("ascii"), re.M)
    available = int(host) * 1024
    memberships = [row.split(":", 2) for row in (proc / "cgroup").read_text("ascii").splitlines()]
    legacy = [path for _, controllers, path in memberships if "memory" in controllers.split(",")]
    unified = [path for index, controllers, path in memberships if index == "0" and not controllers]
    member, = legacy or unified
    filesystem = "cgroup" if legacy else "cgroup2"
    cap, usage = (("memory.limit_in_bytes", "memory.usage_in_bytes") if legacy
                  else ("memory.max", "memory.current"))
    mounts = []
    for row in (proc / "mountinfo").read_text("utf-8", errors="surrogateescape").splitlines():
        left, right = row.split(" - ", 1)
        kind, _, options = right.split()
        if kind == filesystem and (not legacy or "memory" in options.split(",")):
            mounts.append(left.split()[3:5])
    (origin, mount), = mounts
    origin, mount = (re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)
                     for field in (origin, mount))
    root = Path(mount)
    group, origin = PurePosixPath(member), PurePosixPath(origin)
    require(root.is_absolute() and group.is_absolute() and origin.is_absolute()
            and all(".." not in path.parts for path in (root, group, origin)), "memory")
    # With a cgroup namespace the membership can be relative to the mount root.
    relative = group.relative_to(origin) if group.is_relative_to(origin) else group.relative_to("/")
    directory = root.joinpath(*relative.parts)
    require(directory.is_dir(), "memory")
    while True:
        limit_file = directory / cap
        if not legacy and directory == root and origin == PurePosixPath("/") and not limit_file.exists():
            # The true cgroup v2 hierarchy root has no memory.max file.
            require(not (directory / usage).exists() and (directory / "cgroup.controllers").is_file(),
                    "memory")
        else:
            limit = limit_file.read_text("ascii").strip()
            used = int((directory / usage).read_text("ascii"))
            require(used >= 0, "memory")
            if limit != "max" or legacy:
                ceiling = int(limit)
                require(ceiling >= 0, "memory")
                if not legacy or ceiling < (1 << 63) - 65536:
                    available = min(available, max(0, ceiling - used))
        if directory == root:
            return available
        directory = directory.parent


def admit_ram(workspace):
    try:
        require(available_ram() >= RESERVE + workspace, "memory")
    except (OSError, ValueError):
        raise Refused("memory") from None


def request_target(url, name, hop):
    require(len(url) <= 8192 and re.fullmatch(r"[!-~]+", url)
            and "\\" not in url and "#" not in url, "redirect")
    try:
        target = urlsplit(url)
    except ValueError:
        raise Refused("redirect") from None
    host, path = target.netloc, target.path
    source = f"/{REPO}/resolve/{REVISION}/{name}"
    cache = f"/api/resolve-cache/models/{REPO}/{REVISION}/{name}"
    require(target.scheme == "https", "redirect")
    if hop == 0:
        require((host, path, target.query) == (HUB, source, ""), "redirect")
    elif host == HUB:
        require(path in (source, cache), "redirect")
    else:
        require(host in CDNS and re.fullmatch(r"/[A-Za-z0-9._~/-]+", path)
                and all(part not in ("", ".", "..") for part in path[1:].split("/")), "redirect")
    return host, path + ("?" + target.query if target.query else "")


def copy_verified(response, out, pin):
    size, expected = pin
    headers = response.headers
    expected_range = [f"bytes 0-{size - 1}/{size}"] if response.status == 206 else []
    require(headers.get_all("Content-Range", []) == expected_range
            and headers.get_all("Content-Length", []) == [str(size)]
            and not headers.get_all("Transfer-Encoding")
            and headers.get_all("Content-Encoding", []) in ([], ["identity"]), "size")
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        data = response.read(min(remaining, 256 << 10))
        require(data, "size")
        try:
            out.write(data)
        except OSError:
            raise Refused("disk") from None
        remaining -= len(data)
        digest.update(data)
    require(not response.read(1), "size")
    require(digest.hexdigest() == expected, "sha256")


def download(name, out, pin, tls):
    url = f"https://{HUB}/{REPO}/resolve/{REVISION}/{name}"
    try:
        for hop in range(4):
            host, path = request_target(url, name, hop)
            conn = http.client.HTTPSConnection(host, timeout=15, context=tls)
            try:
                conn.request("GET", path, headers={"Accept-Encoding": "identity",
                                                   "Range": f"bytes=0-{pin[0] - 1}"})
                with conn.getresponse() as response:
                    if response.status in (301, 302, 303, 307, 308):
                        locations = response.headers.get_all("Location", [])
                        require(hop < 3 and len(locations) == 1, "redirect")
                        url = locations[0]
                        if url.startswith("/") and not url.startswith("//") and host == HUB:
                            url = f"https://{HUB}" + url
                        continue
                    require(response.status in (200, 206), "download")
                    copy_verified(response, out, pin)
                    return
            finally:
                conn.close()
    except TimeoutError:
        raise Refused("timeout") from None
    except http.client.IncompleteRead:
        raise Refused("size") from None
    except (OSError, http.client.HTTPException):
        raise Refused("download") from None


def download_model(work):
    required = sum(size for size, _ in PINS.values()) + 64 * MIB
    require(shutil.disk_usage(work).free >= required, "disk")
    # This constructor verifies certificates/hostnames without enabling TLS key logging.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_default_certs()
    for name, pin in PINS.items():
        try:
            with (work / name).open("xb") as out:
                download(name, out, pin, tls)
        except OSError:
            raise Refused("disk") from None


def model_input(timm, config, device):
    from PIL import Image, ImageDraw

    # Encode and decode exactly one synthetic JPEG; no files or operator images.
    with io.BytesIO() as jpeg:
        with Image.new("RGB", (192, 128), "#123456") as image:
            ImageDraw.Draw(image).ellipse((40, 20, 150, 100), fill="#fedcba")
            image.save(jpeg, format="JPEG")
        jpeg.seek(0)
        with Image.open(jpeg, formats=["JPEG"]) as image:
            side = max(image.size)
            with Image.new("RGB", (side, side), "white") as square:
                square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
                data = timm.data.resolve_data_config(config["pretrained_cfg"], use_test_size=True)
                transform = timm.data.create_transform(**data)
                return transform(square)[[2, 1, 0]].unsqueeze(0).to(device)


def scores_digest(torch, network, batch, device):
    require(batch.device == device and tuple(batch.shape) == (1, 3, 448, 448)
            and batch.dtype == torch.float32, "forward")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.monotonic()
    with torch.inference_mode():
        logits = network(batch)
        require(logits.device == device and tuple(logits.shape) == (1, CLASSES)
                and logits.dtype == torch.float32, "forward")
        scores = logits.sigmoid()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = int((time.monotonic() - start) * 1000)
        require(torch.isfinite(logits).all().item(), "forward")
        payload = scores.cpu().numpy().astype("<f4", copy=False).tobytes()
    return hashlib.sha256(payload).hexdigest(), elapsed


def infer(work, cpu):
    stage = "device"
    try:
        if not cpu:
            # A Docker container without GPU passthrough must refuse before ML imports.
            require(CUDA_CONTROL.is_char_device(), "device")
        admit_ram(768 * MIB)
        import torch

        require(torch.__version__ == TORCH and torch.version.cuda == CUDA, "runtime")
        device = torch.device("cpu" if cpu else "cuda:0")
        if not cpu:
            require(torch.cuda.is_available(), "device")
            free, _ = torch.cuda.mem_get_info(device)
            require(free >= 1536 * MIB, "device")
        torch.set_num_threads(4)

        stage = "download"
        admit_ram(64 * MIB)
        download_model(work)
        stage = "model"
        admit_ram(1536 * MIB)
        import timm
        from safetensors.torch import load_file

        config = json.loads((work / "config.json").read_text("utf-8"))
        with (work / "selected_tags.csv").open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            require("name" in (rows.fieldnames or []), "model")
            labels = [row["name"] for row in rows]
            require(len(labels) == CLASSES and all(labels) and len(set(labels)) == CLASSES, "model")
        require(config["num_classes"] == CLASSES, "model")
        network = timm.create_model(f"local-dir:{work}", pretrained=False).eval()
        network.load_state_dict(load_file(work / "model.safetensors", device="cpu"), strict=True)
        network.to(device)
        require(all(t.device == device for t in chain(network.parameters(), network.buffers())), "device")

        stage = "forward"
        admit_ram(384 * MIB)
        batch = model_input(timm, config, device)
        digest, elapsed = scores_digest(torch, network, batch, device)
        return {"ok": True, "device": device.type, "model": MODEL, "classes": CLASSES,
                "scores_sha256": digest, "ms": elapsed, "torch": TORCH, "cuda": CUDA}
    except Refused as exc:
        return failure(exc.args[0])
    except Exception:
        return failure(stage)


def worker(work, cpu):
    # Suppress Python and native-library diagnostics. Only the result can reach PID 1.
    with os.fdopen(os.dup(1), "w", encoding="ascii") as output, open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        result = infer(Path(work), cpu)
        output.write(compact(result))
    return int(not result["ok"])


def worker_result(raw, code, cpu):
    require(0 < len(raw) <= 384, "worker")
    result = json.loads(raw)
    require(type(result) is dict and compact(result).encode("ascii") == raw, "worker")
    if (code == 1 and result.get("ok") is False and result.keys() == {"ok", "stage"}
            and type(result["stage"]) is str):
        return failure(result["stage"])
    require(code == 0 and result.get("ok") is True
            and result.keys() == {"ok", "device", "model", "classes", "scores_sha256", "ms", "torch", "cuda"}
            and result["device"] == ("cpu" if cpu else "cuda") and result["model"] == MODEL
            and type(result["classes"]) is int and result["classes"] == CLASSES
            and type(result["scores_sha256"]) is str
            and re.fullmatch(r"[0-9a-f]{64}", result["scores_sha256"])
            and type(result["ms"]) is int and 0 <= result["ms"] <= 600000
            and result["torch"] == TORCH and result["cuda"] == CUDA, "worker")
    return result


def run_worker(work, cpu):
    # Supervise the worker so a stuck DNS, native import or CUDA call cannot
    # bypass the deadline. The same file provides both roles.
    entry = ("import runpy,sys;"
             "raise SystemExit(runpy.run_path(sys.argv[1])['worker'](sys.argv[2],sys.argv[3]=='cpu'))")
    command = [sys.executable, "-IBu", "-c", entry, str(Path(__file__).resolve()),
               str(work), "cpu" if cpu else "cuda"]
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
           if key in os.environ}
    env.update(HOME=str(work), TMPDIR=str(work), HF_HUB_OFFLINE="1", CUDA_CACHE_DISABLE="1")
    child = None
    try:
        # A SIGTERM during fork/exec must not escape before we can kill the child.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        try:
            child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        raw, _ = child.communicate(timeout=CI_TIMEOUT if cpu else CUDA_TIMEOUT)
        return worker_result(raw, child.returncode, cpu)
    except subprocess.TimeoutExpired:
        raise Refused("timeout") from None
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            child.stdout.close()


def main(args):
    def stop(_signal, _frame):
        raise Stopped

    previous = signal.signal(signal.SIGTERM, stop)
    cpu = args == ["--ci-check"]
    try:
        try:
            require(not args or cpu, "arguments")
            require(sys.platform == "linux", "runtime")
            if not cpu:
                require(sys.version_info[:2] == (3, 11) and os.geteuid() == 10001, "runtime")
                claim_attempt()
            with tempfile.TemporaryDirectory(prefix="wdv3-autotest-", dir=TMP) as work:
                result = run_worker(Path(work), cpu)
        except Stopped:
            result = failure("stopped")
        except Refused as exc:
            result = failure(exc.args[0])
        except OSError:
            result = failure("disk")
        except Exception:
            result = failure("worker")

        print(PREFIX + compact(result), flush=True)
        if cpu or not result["ok"]:
            return int(not result["ok"])
        while True:
            signal.pause()
    except Stopped:
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
