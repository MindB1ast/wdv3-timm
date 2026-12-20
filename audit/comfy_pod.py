"""Standalone Linux side of the private SSH stdio tunnel. No Manager imports."""
import base64
import contextlib
import hashlib
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import HTTPRedirectHandler, build_opener, ProxyHandler
import zipfile


def check(ok, message):
    if not ok:
        raise ValueError(message)


class SecureRedirect(HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):
        # urllib otherwise drains an unbounded redirect body before following.
        fp.close()
        return super().http_error_302(req, BytesIO(), code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check(newurl.startswith("https://"), "insecure resource redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path, item):
    with path.open("rb") as stream:
        check(path.stat().st_size == item["size"] and
              hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"],
              "resource integrity")


def fetch(cache, item, cached, meter):
    dest = cache / item["sha256"]
    if cached or dest.exists():
        check(not dest.is_symlink() and dest.is_file(), "cache miss")
        verify(dest, item)
        return dest, 0
    with build_opener(ProxyHandler({}), SecureRedirect()).open(item["url"], timeout=30) as src:
        check(src.status == 200 and int(src.headers["Content-Length"]) == item["size"],
              "invalid resource size")
        out = tempfile.NamedTemporaryFile(dir=cache, delete=False)
        path = Path(out.name)
        try:
            with out:
                left = item["size"]
                while left:
                    chunk = src.read1(min(left, 1024**2))
                    check(chunk, "truncated resource")
                    meter["bytes"] += len(chunk)
                    check(meter["bytes"] <= meter["limit"], "traffic")
                    if meter["bytes"] >= meter["next"]:
                        reply({"progress": meter["bytes"]})
                        meter["next"] = meter["bytes"] + 64*1024**2
                    out.write(chunk)
                    left -= len(chunk)
            verify(path, item)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)
    return dest, item["size"]


def hardware(driver_row):
    driver, vram, capability = [v.strip() for v in driver_row.split(",")]
    check(tuple(map(int, driver.split("."))) >= (570, 124, 6), "CUDA 12.8 driver")
    check(int(vram) >= 10240 and float(capability) >= 8.0, "VRAM or compute capability")


def preflight():
    check(sys.platform == "linux" and platform.machine() == "x86_64"
          and sys.version_info[:2] == (3, 12) and platform.python_implementation() == "CPython",
          "Linux x86_64 CPython 3.12 required")
    libc, version = platform.libc_ver()
    check(libc == "glibc" and tuple(map(int, version.split("."))) >= (2, 28), "glibc 2.28 required")
    check(os.geteuid() == 0 and hasattr(os, "unshare") and shutil.which("ip"),
          "privileged network bootstrap unavailable")
    # Test the exact network operations in a disposable child before large transfers.
    subprocess.run(["unshare", "-n", "ip", "link", "set", "lo", "up"], check=True, timeout=10)
    row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,memory.free,compute_cap",
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    hardware(row.strip())


def isolation(pid):
    child = Path("/proc")/str(pid)
    fields = dict(line.split(":", 1) for line in (child/"status").read_text().splitlines()
                  if ":" in line)
    check(os.getresuid() == (65534,)*3 and os.getresgid() == (65534,)*3 and not os.getgroups()
          and fields["Uid"].split() == ["65534"]*4 and fields["Gid"].split() == ["65534"]*4
          and not fields["Groups"].strip()
          and (child/"ns/net").samefile("/proc/self/ns/net")
          and all(int(fields[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapAmb", "CapInh"))
          and int(fields["NoNewPrivs"]) == 1 and socket.if_nameindex() == [(1, "lo")],
          "privilege or network isolation failed")
    return dict(uid=65534, gid=65534, capabilities=0, no_new_privs=True,
                interfaces=["lo"], same_netns=True)


def base_branch(template):
    """Resolve the non-turbo branch of the pinned upstream subgraph, never execute it."""
    group, = template["definitions"]["subgraphs"]
    top = {n["id"]: n for n in template["nodes"]}
    nodes = {n["id"]: n for n in group["nodes"]}
    check(top[90]["type"] == group["id"] and top[46]["type"] == "SaveImage"
          and [link[1:] for link in template["links"] if link[3] == 46] == [[90, 0, 46, 0, "IMAGE"]],
          "template output")
    links = {(r["target_id"], r["target_slot"]): (r["origin_id"], r["origin_slot"])
             for r in group["links"]}
    check(len(links) == len(group["links"]) and links[-20, 0] == (73, 0), "ambiguous template")
    check(nodes[89]["type"] == "PrimitiveBoolean" and nodes[89]["widgets_values"] == [False],
          "turbo enabled")
    for switch in (84, 85, 87):
        check(nodes[switch]["type"] == "ComfySwitchNode"
              and [i["name"] for i in nodes[switch]["inputs"]] == ["on_false", "on_true", "switch"]
              and links[switch, 2] == (89, 0), "unknown switch")
    check(links[76, 5] == (85, 0) and links[76, 6] == (87, 0)
          and links[85, 0] == (79, 0) and links[87, 0] == (86, 0)
          and nodes[79]["type"] == "PrimitiveInt" and nodes[86]["type"] == "PrimitiveFloat",
          "unknown sampler controls")
    widgets = {71: "clip_name type device", 72: "vae_name", 78: "unet_name weight_dtype",
               74: "width height batch_size", 75: "text", 77: "text",
               76: "seed control steps cfg sampler_name scheduler denoise", 73: ""}
    result = {}
    for key, names in widgets.items():
        node = nodes[key]
        args = dict(zip(names.split(), node["widgets_values"], strict=True))
        for slot, port in enumerate(node["inputs"]):
            if (key, slot) not in links:
                continue
            src, index = links[key, slot]
            if src == -10 or (key == 76 and slot in (5, 6)):
                continue
            if src == 84 and index == 0:
                src, index = links[84, 0]
            args[port["name"]] = [str(src), index]
        result[str(key)] = dict(class_type=node["type"], inputs=args)
    sampler = result["76"]["inputs"]
    sampler.pop("control")
    sampler.update(seed=0, steps=nodes[79]["widgets_values"][0],
                   cfg=float(nodes[86]["widgets_values"][0]), denoise=float(sampler["denoise"]))
    result["77"]["inputs"]["text"] = ""
    result["74"]["inputs"].update(width=1024, height=1024)
    prefix, = top[46]["widgets_values"]
    result["46"] = dict(class_type="SaveImage", inputs=dict(images=["73", 0], filename_prefix=prefix))
    return result


def branch_hash(template):
    raw = json.dumps(base_branch(template), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def prepare(root, config):
    cache = Path.home() / ".wdv3-comfy-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    check(not cache.is_symlink() and cache.stat().st_dev == root.stat().st_dev
          and (sys.platform != "linux" or (cache.stat().st_uid == os.geteuid()
                                          and not cache.stat().st_mode & 0o077)), "unsafe cache")
    check(shutil.disk_usage(root).free >= config["space"], "disk")
    preflight()
    meter = config["meter"]
    used = 0
    verified = {}
    for item in config["files"]:
        sha = item["sha256"]
        if sha not in config["cached"] and not (cache/sha).exists():
            check(used + item["size"] <= config["inbound_bytes"], "traffic")
        path, count = fetch(cache, item, sha in config["cached"], meter)
        used += count
        check(used <= config["inbound_bytes"], "traffic")
        verified[item["name"]] = sha
        name = item["name"]
        if name == "template.json":
            check(branch_hash(json.loads(path.read_bytes())) == config["branch_hash"], "template mismatch")
        if name.endswith((".whl", ".safetensors")):
            os.chmod(path, 0o444)
        if name.endswith(".safetensors"):
            target = root / "models" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, target)
        elif name.endswith(".whl"):
            os.link(path, root / name)
        elif name == "comfy.zip":
            with zipfile.ZipFile(path) as archive:
                archive.extractall(root)
    # No external interfaces exist during package installation or inference.
    os.unshare(os.CLONE_NEWNET)
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    import ctypes
    for path in root.rglob("*"):
        if path.stat().st_nlink == 1 or path.is_dir():
            os.chown(path, 65534, 65534, follow_symlinks=False)
    os.chown(root, 65534, 65534)
    os.chdir(root)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    os.environ.clear()
    os.environ.update(PATH=os.defpath, HOME=str(root), TMPDIR=str(root))
    check(ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) == 0, "no_new_privs")
    isolation("self")
    return used, verified


def http(route, body=None):
    conn = HTTPConnection("127.0.0.1", 8188, timeout=15)
    try:
        conn.request("GET" if body is None else "POST", route,
                     None if body is None else json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read(8_000_001)
        check(response.status == 200 and len(data) <= 8_000_000, "ComfyUI response")
        return json.loads(data) if data else {}
    finally:
        conn.close()


def locked_wheels(root, files):
    wheels = {item["name"]: item for item in files if item["name"].endswith(".whl")}
    check(wheels and set(wheels) == {p.name for p in root.glob("*.whl")}, "unexpected wheel")
    for name, item in wheels.items():
        path = root/name
        check(not path.is_symlink() and path.is_file(), "unsafe wheel")
        verify(path, item)
    return [str(root/name) for name in wheels]


@contextlib.contextmanager
def server(root, files):
    wheels = locked_wheels(root, files)
    code, = root.glob("ComfyUI-*")
    env = dict(PATH=os.defpath, HOME=str(root), HF_HUB_OFFLINE="1",
               PYTHONNOUSERSITE="1", TMPDIR=str(root))
    subprocess.run([sys.executable, "-m", "venv", str(root/"env")], env=env,
                   check=True, stdout=subprocess.DEVNULL)
    python = str(root/"env/bin/python")
    subprocess.run([python, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
                    "--only-binary=:all:", *wheels], check=True, env=env, stdout=subprocess.DEVNULL)
    subprocess.run([python, "-m", "pip", "--isolated", "check"], check=True, env=env,
                   stdout=subprocess.DEVNULL)
    proc = subprocess.Popen([python, "main.py", "--listen", "127.0.0.1", "--port", "8188",
                             "--base-directory", str(root), "--offline", "--disable-all-custom-nodes",
                             "--disable-auto-launch", "--disable-metadata"],
                            cwd=code, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            check(proc.poll() is None, "ComfyUI exited")
            try:
                stats = http("/system_stats")
                break
            except ConnectionRefusedError:
                time.sleep(1)
        else:
            raise TimeoutError("ComfyUI startup")
        sockets = [row.split()[1] for table in ("tcp", "tcp6")
                   for row in Path("/proc/net", table).read_text().splitlines()[1:]
                   if row.split()[3] == "0A"]
        check(sockets == ["0100007F:1FFC"], "non-loopback listener")
        yield dict(stats, isolation=isolation(proc.pid)), sockets
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def result(root, uid):
    history = http("/history/"+uid).get(uid)
    if not history:
        return {}
    if history["status"]["completed"] is not True:
        return {"error": "execution_failed"}
    output, = history["outputs"]["46"]["images"]
    name = output["filename"]
    check(output["type"] == "output" and not output["subfolder"]
          and re.fullmatch(r"Anima_\d+_\.png", name), "unexpected output")
    path = root/"output"/name
    check(not path.is_symlink() and path.stat().st_size <= 12_000_000, "invalid PNG")
    data = path.read_bytes()
    return dict(history=history, png=base64.b64encode(data).decode(),
                sha256=hashlib.sha256(data).hexdigest())


def reply(value):
    print(json.dumps(value, separators=(",", ":")), flush=True)


def serve(root, config):
    meter = config["meter"] = dict(bytes=0, limit=config["inbound_bytes"], next=64*1024**2)
    try:
        used, files = prepare(root, config)
    except Exception:
        reply(dict(failed="prepare", used=meter["bytes"]))
        raise
    reply({"progress": used})
    with server(root, config["files"]) as (stats, sockets):
        nodes = http("/object_info")
        reply(dict(used=used, files=files, devices=stats["devices"], system=stats["system"],
                   sockets=sockets, isolation=stats["isolation"],
                   nodes={k: nodes[k] for k in config["required"]}, free=shutil.disk_usage(root).free))
        own = set()
        for line in sys.stdin:
            msg = json.loads(line)
            def respond(payload):
                reply(dict(request=msg["request"], payload=payload))
            if msg["op"] == "close":
                return msg["request"]
            uid = msg["prompt_id"]
            check(re.fullmatch("[0-9a-f-]{36}", uid), "invalid job")
            if msg["op"] == "submit":
                check(len(own) < 2 and uid not in own, "duplicate")
                own.add(uid)
                try:
                    ack = http("/prompt", dict(prompt=msg["prompt"], prompt_id=uid))
                except (OSError, HTTPException, ValueError):
                    ack = {"unknown": uid}
                respond(ack)
            elif msg["op"] == "reconcile" and uid in own:
                found = result(root, uid)
                if found:
                    respond(found)
                else:
                    queue = http("/queue")
                    respond({"queued": any(row[1] == uid and row[2] == msg["prompt"]
                                           for key in ("queue_running", "queue_pending")
                                           for row in queue[key])})
            elif msg["op"] == "history" and uid in own:
                respond(result(root, uid))
            elif msg["op"] == "cancel" and uid in own:
                http("/queue", {"delete": [uid]})
                http("/interrupt", {"prompt_id": uid})
                respond({"cancelled": uid})
            else:
                raise ValueError("unexpected operation")


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        request = serve(Path(folder), json.loads(input()))
    reply({"request": request, "payload": {"clean": True}})
