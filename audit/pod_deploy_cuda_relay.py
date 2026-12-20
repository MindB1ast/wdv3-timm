"""Root-owned forced-command relay for linux-cuda-v1. No variable commands.

Linux host side of the private wire in ``docs/pod-lifecycle-cuda.md``,
between the operator adapter (``audit.pod_deploy_cuda.LinuxCuda``)
and the resident process inside the container. Mirrors the prepare
helper in ``audit.pod_deploy_host`` exactly in shape: trusted root
configuration lives separately from the untrusted signed input,
launch is one-time and only on a valid signed deliver request bound
to the pre-approved launch manifest and rental, and the container
identity is re-verified (inspect evidence plus loopback listener)
before and after the single signed exchange. The runtime role is
confirmed by the HMAC of the control protocol itself; this relay
only ever speaks of the *deployment* role from the approved host
configuration.

Deployment installs this file together with ``pod_deploy_host.py``
(listener/digest helpers reused) and ``pod_deploy_cuda_host.py``
(argv/evidence) in the root-only directory; the forced command
``wdv3-cuda-v1`` invokes it with no arguments. Nothing here runs at
import time, and no key material is ever printed: failures exit 1
with no output, exactly like prepare.
"""
import hashlib
import hmac
import json
import math
import os
import re
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # forced-command script mode on the host
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pod_deploy_cuda_host import (CONTROL, PROFILE, SECRETS, build_argv,
                                      evidence as cuda_evidence,
                                      validate_approved, verify_volume,
                                      volume_name)
    from pod_deploy_host import check, digest, listener
else:  # package mode (repo/tests): pod_deploy_cuda_host is a sibling audit module
    from .pod_deploy_cuda_host import (CONTROL, PROFILE, SECRETS, build_argv,
                                       evidence as cuda_evidence,
                                       validate_approved, verify_volume,
                                       volume_name)
    from .pod_deploy_host import check, digest, listener

ROOT = "/etc/wdv3"
LIMIT = 8192
DOCKER = "/usr/bin/docker"


def _unique(pairs):
    out = {}
    for key, value in pairs:
        check(key not in out)  # duplicate JSON keys never parse silently
        out[key] = value
    return out


def _read_json(path):
    """Read one root-owned JSON file through a verified open descriptor.

    The parent directory must be the trusted root-owned directory
    (0700, uid/gid 0, no symlink) and the file itself a regular
    no-follow open: uid/gid 0 and mode exactly 0400 or 0600 as
    reported by ``fstat`` on the *open* descriptor, never by a
    path lookup that could race a substitution.
    """
    path = Path(path)
    dirstat = os.lstat(path.parent)
    check(stat.S_ISDIR(dirstat.st_mode) and dirstat.st_uid == 0
          and dirstat.st_gid == 0 and stat.S_IMODE(dirstat.st_mode) == 0o700)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        filestat = os.fstat(fd)
        check(stat.S_ISREG(filestat.st_mode) and filestat.st_uid == 0
              and filestat.st_gid == 0
              and stat.S_IMODE(filestat.st_mode) in (0o400, 0o600))
        with os.fdopen(fd, "rb") as stream:
            fd = None
            if path.name == "cuda-preview.json":
                raw = stream.read((1 << 20) + 1)
                check(len(raw) <= 1 << 20)
            else:
                raw = stream.read()
            return json.loads(raw, object_pairs_hook=_unique)
    finally:
        if fd is not None:
            os.close(fd)


def _image_record(root, approved):
    """Strictly validated root record of the approved image's code hashes.

    Schema (operator-provisioned from the build manifest, see docs):
    ``{"image": <approved image id>, "code": {"lifecycle": <sha256>,
    "lifecycle_cuda": <sha256>, "cuda_service": <sha256>}}`` -- the
    exact code digests ``resources_pin`` hashes inside the image.
    """
    record = _read_json(Path(root) / "cuda-image.json")
    check(type(record) is dict and set(record) == {"image", "code"}
          and record["image"] == approved["image"]
          and type(record["code"]) is dict
          and set(record["code"]) == {"lifecycle", "lifecycle_cuda",
                                      "cuda_service"}
          and all(type(v) is str and len(v) == 64
                  and all(c in "0123456789abcdef" for c in v)
                  for v in record["code"].values()))
    return record["code"]


def _run(argv):
    """One fixed docker invocation; no shell, caller supplies no argv parts."""
    result = subprocess.run(
        argv, env={"PATH": "/usr/bin:/bin", "HOME": "/root"},
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=8)
    return result.stdout


def _inspect(role):
    out = _run([DOCKER, "--host=unix:///var/run/docker.sock",
                "container", "inspect", f"wdv3-cuda-{role}"])
    container, = json.loads(out)
    return container


def _slots_digest(template):
    """digest(slots) exactly as lifecycle computes slot ids (standalone)."""
    ids = [digest([digest(slot["plan"]), slot["journal_id"]])
           for slot in template["slots"]]
    return digest(ids)


def _expected_manifest(template, approved, stored, key, code):
    """The launch manifest the trusted template+approved pair must imply.

    ``key`` is recomputed from the template's control key (never taken
    from the stored manifest, so the template key is bound to the
    external launch pin through this comparison). ``resources`` is
    recomputed exactly as ``lifecycle_cuda.resources_pin`` does --
    over the raw template slots and limits plus the code hashes from
    the separate root image record -- never copied from stored, so
    tampering with template slots/settings/limits under an unchanged
    stored manifest refuses before Docker.
    """
    limits = template["limits"]
    body = dict(profile=PROFILE, role=approved["role"],
                slots=template["slots"], limits=limits, code=code)
    if "preview_sha256" in template:
        body["preview_sha256"] = template["preview_sha256"]
    resources = digest(body)
    return dict(
        profile=PROFILE, role=approved["role"], image=approved["image"],
        memory=approved["memory"], host=digest(approved),
        node=limits["node"], environment=limits["environment"],
        resources=resources,
        key=hashlib.sha256(key).hexdigest(),
        slots=_slots_digest(template), deadline=template["deadline"])


_LIMIT_KEYS = {"image", "node", "environment", "host_sha256", "memory",
               "ram", "vram", "disk", "max_entries", "max_bytes", "untils",
               "search_inputs_sha256"}
_DELIVER_KEYS = {"profile", "role", "action", "sequence", "nonce", "binding",
                 "slots", "runtime", "expires", "until", "deadline", "image",
                 "memory", "resources", "environment", "ram", "vram", "disk",
                 "node", "slot", "launch", "rental"}


def _check_limits(template, approved, key):
    """Strict limits schema, exactly as lifecycle_cuda enforces it."""
    limits = template["limits"]
    check(type(limits) is dict and set(limits) == _LIMIT_KEYS)
    check(all(type(limits[k]) is str and len(limits[k]) == 64
              and all(c in "0123456789abcdef" for c in limits[k])
              for k in ("image", "node", "environment", "host_sha256")))
    check(all(type(limits[k]) is int and limits[k] > 0
              for k in ("memory", "ram", "vram", "disk",
                        "max_entries", "max_bytes")))
    check(limits["host_sha256"] == digest(approved)
          and limits["image"] == approved["image"]
          and limits["memory"] == approved["memory"])
    check(limits["ram"] <= limits["memory"]
          and limits["max_bytes"] + (768 << 20) <= limits["memory"])
    untils = limits["untils"]
    check(type(template["deadline"]) is int
          and type(untils) is list and len(untils) == len(template["slots"])
          and all(type(t) is int and 0 < t <= template["deadline"] for t in untils)
          and untils == sorted(untils) and untils[-1] == template["deadline"])
    if approved["role"] == "tag":
        check(limits["search_inputs_sha256"] is None)
    else:
        check(type(limits["search_inputs_sha256"]) is str
              and len(limits["search_inputs_sha256"]) == 64)
    check(type(template["slots"]) is list and template["slots"]
          and all(type(s) is dict and type(s.get("plan")) is dict
                  and type(s.get("journal_id")) is str
                  and len(s["journal_id"]) == 32
                  and all(c in "0123456789abcdef" for c in s["journal_id"])
                  for s in template["slots"]))


def _check_deliver(request, stored, limits):
    """Exact deliver schema/types against limits, before any Docker call."""
    check(type(request) is dict and set(request) == _DELIVER_KEYS)
    check(request["profile"] == PROFILE and request["action"] == "deliver"
          and request["runtime"] is None and request["slot"] is None)
    check(type(request["sequence"]) is int and request["sequence"] == 0
          and type(request["until"]) is int and request["until"] == 0)
    check(type(request["nonce"]) is str and len(request["nonce"]) == 32
          and all(c in "0123456789abcdef" for c in request["nonce"]))
    check(all(type(request[k]) is str and len(request[k]) == 64
              and all(c in "0123456789abcdef" for c in request[k])
              for k in ("binding", "slots", "resources", "environment",
                        "node", "launch", "image")))
    # Exact type+value match against limits, mirroring
    # lifecycle_cuda.check_request: memory must be int (2147483648.0
    # is not the int 2147483648), ram/vram/disk likewise.
    check(all(type(request[k]) is type(limits[k]) and request[k] == limits[k]
              for k in ("image", "memory", "environment", "ram", "vram",
                        "disk", "node")))
    check(type(request["expires"]) in (int, float)
          and math.isfinite(request["expires"])
          and type(request["deadline"]) is int)
    rental = request["rental"]
    check(type(rental) is dict
          and set(rental) == {"instance_id", "session", "generation", "deadline"}
          and type(rental["instance_id"]) is str
          and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", rental["instance_id"])
          and type(rental["session"]) is str and len(rental["session"]) == 32
          and all(c in "0123456789abcdef" for c in rental["session"])
          and type(rental["generation"]) is int and rental["generation"] > 0
          and type(rental["deadline"]) in (int, float)
          and math.isfinite(rental["deadline"]))


def _preview_record(root, template):
    """Standalone host check. The resident also reconstructs the typed header."""
    check(template["role"] == "search")
    record = _read_json(Path(root) / "cuda-preview.json")
    check(type(record) is dict and set(record) == {
        "header", "journal_id", "node", "environment", "token_sha256", "preview_token",
        "key", "maximum", "timeout_s", "close_reserve_s"}
        and digest(record) == template["preview_sha256"])
    slot = template["slots"][-1]
    limits = template["limits"]
    check(record["journal_id"] == slot["journal_id"]
          and slot["role"] == slot["plan"]["role"] == slot["plan"]["partition"] == "search"
          and all(record[k] == limits[k] for k in ("node", "environment"))
          and record["token_sha256"] == hashlib.sha256(slot["token"].encode("ascii")).hexdigest())
    header = record["header"]
    fields = {"part", "encoding", "plan_sha256", "sealed_manifest_sha256",
              "run_id_sha256", "split_sha256", "search_sha256", "frames"}
    check(type(header) is dict and header.get("part") == "search"
          and header.get("encoding") == "rgb-zlib-v2"
          and ((set(header) == fields | {"scope"} and header["scope"] == "pod-report-before-replay-v1")
               or set(header) == fields | {"manifest_sha256", "run_sha256"})
          and header["plan_sha256"] == digest(slot["plan"])
          and header["sealed_manifest_sha256"] == slot["plan"]["split_sha256"])
    frames = header["frames"]
    check(type(frames) is list and 0 < len(frames) <= 100)
    entries = {e["ref"]: e for e in slot["entries"]}
    for frame in frames:
        check(type(frame) is dict and set(frame) == {
            "ref", "frame_sha256", "image_sha256", "pixel_sha256", "width", "height", "regions"}
            and type(frame["ref"]) is str and re.fullmatch("[0-9a-f]{32}", frame["ref"])
            and frame["ref"] in entries and type(frame["regions"]) is list and len(frame["regions"]) <= 32)
        entry = entries[frame["ref"]]
        check(entry["image_sha256"] == frame["image_sha256"] and entry.get("cdn_md5") is None
              and all(type(frame[k]) is int and frame[k] > 0 for k in ("width", "height"))
              and 1 < frame["width"] * frame["height"] <= 50_000_000
              and sorted((entry["width"], entry["height"])) == sorted((frame["width"], frame["height"])))
        for region in frame["regions"]:
            check(type(region) is dict and set(region) == {"region_sha256", "bbox"}
                  and type(region["bbox"]) is list and len(region["bbox"]) == 4
                  and all(type(n) is int for n in region["bbox"]))
            x, y, right, bottom = region["bbox"]
            check(0 <= x < right <= frame["width"] and 0 <= y < bottom <= frame["height"])
        check(len({r["region_sha256"] for r in frame["regions"]}) == len(frame["regions"]))
    for name in ("ref", "frame_sha256", "image_sha256", "pixel_sha256"):
        check(len({f[name] for f in frames}) == len(frames))
    for row in (record, header, *frames, *(r for f in frames for r in f["regions"])):
        for name, value in row.items():
            if name.endswith("_sha256") or name in ("key", "preview_token", "node", "environment"):
                check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) and value != "0"*64)
    raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    count = len(frames)
    ceiling = len(raw) + 32 + 4 * count + min(16 << 20, count * (256 << 10))
    check(len(raw) <= 512 << 10 and type(record["maximum"]) is int
          and ceiling <= record["maximum"] <= (512 << 10) + (16 << 20) + 432
          and type(record["timeout_s"]) is int and 1 <= record["timeout_s"] <= 30
          and type(record["close_reserve_s"]) is int and record["close_reserve_s"] >= 5)
    seen = {record["key"], record["preview_token"], hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(bytes.fromhex(record["key"])).hexdigest(),
            hashlib.sha256(record["preview_token"].encode()).hexdigest()}
    check(len(seen) == 5)
    for secret in (template["control_key"], *(s["token"] for s in template["slots"])):
        value = secret.encode("ascii")
        forms = {secret.lower(), value.hex(), hashlib.sha256(value).hexdigest()}
        if re.fullmatch("[0-9a-fA-F]{64}", secret):
            forms.add(hashlib.sha256(bytes.fromhex(secret)).hexdigest())
        check(seen.isdisjoint(forms))
        seen.update(forms)
    return record


def launch(request, mac, *, root=ROOT, secrets=SECRETS, control=CONTROL):
    """One-time signed launch. A second launch of the same pin refuses."""
    approved = validate_approved(_read_json(Path(root) / "cuda-approved.json"))
    template = _read_json(Path(root) / "cuda-series-template.json")
    stored = _read_json(Path(root) / "cuda-launch.json")
    check(type(template.get("control_key")) is str
          and len(template["control_key"]) == 64
          and all(c in "0123456789abcdef" for c in template["control_key"]))
    key = bytes.fromhex(template["control_key"])
    check(len(key) == 32
          and hmac.compare_digest(
              mac, hmac.digest(key, digest(request).encode(), "sha256").hex()))
    check(request["action"] == "deliver" and request["sequence"] == 0
          and request["profile"] == PROFILE and request["role"] == approved["role"]
          and request.get("runtime") is None)
    fields = {"profile", "role", "slots", "limits", "control_key", "deadline"}
    check(set(template) in (fields, fields | {"preview_sha256"})
          and "binding" not in template
          and template["profile"] == PROFILE and template["role"] == approved["role"])
    _check_limits(template, approved, key)
    limits = template["limits"]
    code = _image_record(root, approved)
    check(stored == _expected_manifest(template, approved, stored, key, code)
          and request["launch"] == digest(stored))
    _check_deliver(request, stored, limits)
    check(set(request["rental"]) == {"instance_id", "session", "generation", "deadline"}
          and digest(request["rental"]) == request["binding"])
    check(request["deadline"] == stored["deadline"] < request["rental"]["deadline"])
    check(all(request[k] == stored[k] for k in
              ("image", "memory", "node", "environment", "resources", "slots", "deadline")))
    if "preview_sha256" in template:
        template["preview"] = _preview_record(root, template)
    check(time.time() + 10 < request["expires"]
          <= min(request["deadline"], time.time() + 55))
    cid = _launch_container(request, approved, template, root, secrets, control)
    return cid


def _launch_container(request, approved, template, root, secrets, control):
    volume = json.loads(_run([DOCKER, "--host=unix:///var/run/docker.sock",
                              "volume", "inspect",
                              volume_name(approved["role"])]))
    volume, = volume
    verify_volume(volume, approved["role"])
    check(not any(Path(secrets).iterdir()) and not any(Path(control).iterdir()))
    check(time.time() + 10 < request["expires"]
          <= min(request["deadline"], time.time() + 55))
    # One-time marker: a replayed launch pin refuses before any run.
    Path(root, "started-" + request["launch"]).touch(mode=0o600, exist_ok=False)
    install_config(dict(template, binding=request["rental"]), secrets_dir=secrets)
    _check_series_file(secrets)  # installed file, verified on its real fd
    check(time.time() + 8 < request["expires"])
    cid = _run(build_argv(approved)).decode().strip()
    check(len(cid) == 64 and all(c in "0123456789abcdef" for c in cid))
    end = time.monotonic() + 10
    while time.monotonic() < end and time.time() < request["expires"]:
        if Path(control, "resident.sock").is_socket():
            obj = _inspect(approved["role"])
            check(obj["Id"] == cid)
            try:
                listener(obj["State"]["Pid"])
                return cid
            except ValueError:
                pass
        time.sleep(.1)
    raise TimeoutError


def _check_series_file(secrets_dir):
    """Verify the installed series.json on an actually-open descriptor.

    Regular file opened no-follow (a symlink refuses at open), owned
    uid/gid 10001 with mode exactly 0400 as reported by ``fstat`` on
    that descriptor -- never by a path lookup that could race a
    substitution between check and container start.
    """
    try:
        fd = os.open(Path(secrets_dir, "series.json"),
                     os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise ValueError("unverified cuda container") from None
    try:
        info = os.fstat(fd)
        check(stat.S_ISREG(info.st_mode) and info.st_uid == 10001
              and info.st_gid == 10001
              and stat.S_IMODE(info.st_mode) == 0o400)
    finally:
        os.close(fd)


def install_config(config, *, secrets_dir=SECRETS):
    with Path(secrets_dir, "series.json").open("xb") as out:
        os.fchmod(out.fileno(), 0o400)
        out.write(json.dumps(config, allow_nan=False).encode())
        out.flush()
        os.fsync(out.fileno())
        os.fchown(out.fileno(), 10001, 10001)


def relay(line, *, root=ROOT, secrets=SECRETS, control=CONTROL):
    """One signed line in, one host-proof line + the process reply out."""
    check(len(line) <= LIMIT and line.endswith(b"\n"))
    parsed = json.loads(line, object_pairs_hook=_unique)
    check(type(parsed) is list and len(parsed) == 2)
    # The forwarded line must be byte-identical to lifecycle.signed's
    # compact serialisation: respaced/reordered input is not the
    # signed line the container will verify, so refuse it here.
    check(json.dumps(parsed, separators=(",", ":")).encode() + b"\n" == line)
    request, mac = parsed
    check(type(request) is dict)
    approved = validate_approved(_read_json(Path(root) / "cuda-approved.json"))
    check(request["role"] == approved["role"])  # deployment role only
    for path in (control, secrets):
        info = Path(path).lstat()
        check(stat.S_ISDIR(info.st_mode) and info.st_uid == info.st_gid == 10001
              and stat.S_IMODE(info.st_mode) == 0o700)
    cid = launch(request, mac, root=root, secrets=secrets, control=control) \
        if "launch" in request else None
    check({p.name for p in Path(secrets).iterdir()} == {"series.json"})
    check(not Path(secrets, "series.json").is_symlink())
    _check_series_file(secrets)  # re-verified on the open descriptor
    with socket.socket(socket.AF_UNIX) as channel:
        channel.settimeout(45)
        channel.connect(control + "/resident.sock")
        peer = struct.unpack(
            "3i", channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        listener(peer[0])  # loopback listener owned by the actual peer pid
        proof = cuda_evidence(_inspect(approved["role"]), peer, approved)
        check(cid is None or cid == proof["container"])
        channel.sendall(line)
        with channel.makefile("rb") as stream:
            reply = stream.readline(LIMIT + 1)
        check(reply.endswith(b"\n") and len(reply) <= LIMIT)
        # Also after the reply -- including a close reply: the resident
        # process still owns the listener (it serves 503 after close),
        # so the same peer pid must still be listening.
        listener(peer[0])
        check(cuda_evidence(_inspect(approved["role"]), peer, approved) == proof)
        proof["launched"] = cid is not None
        return json.dumps(proof, separators=(",", ":")).encode() + b"\n" + reply


if __name__ == "__main__":
    try:
        try:
            signal.alarm(55)
        except (AttributeError, OSError):
            pass  # not POSIX: the euid check below refuses cleanly anyway
        check(os.geteuid() == 0 and len(sys.argv) == 1)
        sys.stdout.buffer.write(relay(sys.stdin.buffer.readline(LIMIT + 1)))
    except Exception:
        sys.exit(1)
