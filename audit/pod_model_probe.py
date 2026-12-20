"""Offline R4 smoke only, inside an already isolated disposable Linux tenant.

Run with the verified cu126 venv/bin/python -IB, --app, --models and a fresh
--work. This is neither transport attestation nor production acceptance.
"""
import argparse
from dataclasses import asdict
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time


_APP = "978c99969ac5ce1d4884e27acd4ef8b5fbdf56462d9c3c098332cde072433fdd"
_MODELS = "38625c8adaec3c7181f553a3512ce9b408d18bbcf28ab06d00b35af72fa63edf"
_WD = "animetimm/caformer_b36.dbv4-full"
_METADATA = f"wd/{_WD}/.cache/huggingface/download/config.json.metadata"
_REFUSALS = {b'{"refused":"' + reason.encode() + b'"}\n': "startup_" + reason
             for reason in ("memory", "low_ram", "cuda_unavailable")}
_STAGES = ("setup", "pins", "plan", "cgroup_available", "preflight_memory",
           "startup", "startup_timeout", "startup_exit", *_REFUSALS.values(), "auth", "health", "upload",
           "submit", "inference", "result", "archive", "shutdown")
_SUCCESS = dict(success=True, stage="smoke", device="cuda", schema="pod-inference-jsonl-v2",
                unauthorized=401, health=True, full=True, person=True, face=True, stopped=True)


def _check(ok):
    if not ok:
        raise ValueError("probe check failed")


def _wire(message):
    return json.dumps(message, sort_keys=True, separators=(",", ":")).encode()


def summary(raw: bytes) -> dict:
    """Only our canonical one-line messages; never reflect untrusted bytes."""
    _check(type(raw) is bytes and len(raw) <= 4096)
    for msg in [_SUCCESS, *(dict(success=False, stage=s) for s in _STAGES)]:
        if raw in (_wire(msg), _wire(msg) + b"\n"):
            return msg.copy()
    raise ValueError("invalid smoke summary")


def _files(root):
    files = {}
    for path in root.rglob("*"):
        _check(not path.is_symlink())
        if path.is_dir():
            continue
        _check(path.is_file() and path.stat().st_nlink == 1)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        files[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=sha)
    return files


def _pins(app, models):
    _check(hashlib.sha256(_wire(_files(app))).hexdigest() == _APP)
    files = _files(models)
    _check(files.pop("models.json")["sha256"] == _MODELS)
    raw = (models / "models.json").read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == _MODELS)
    manifest = json.loads(raw)
    expected = manifest["files"].copy()
    expected.pop(_METADATA)
    _check(len(expected) == 7 and files == expected)
    return manifest


def _plan(models, work, manifest):
    from PIL import Image, ImageDraw
    from manager.optimizer_contract import validate_profile
    from wdv3_server.archive_stream import V2
    from wdv3_server.contract import PROTOCOL, Plan, digest
    from wdv3_server.inference import Inference, version_pin
    from wdv3_server.manifest import LIMITS, Memory, Original, schedule

    buf = io.BytesIO()
    with Image.new("RGB", (1024, 768), "#123456") as image:
        ImageDraw.Draw(image).ellipse((300, 180, 724, 604), fill="#fedcba")
        image.save(buf, format="JPEG")
    jpeg = buf.getvalue()
    entry = Original(secrets.token_hex(16), hashlib.sha256(jpeg).hexdigest(),
                     len(jpeg), "jpg", 1024, 768)
    wd = manifest["taggers"][_WD]
    profile = validate_profile(dict(
        schema_version=1, name="R4 smoke", full=dict(gen_threshold=.35, char_threshold=.85),
        tagger=dict(model=_WD, weights_sha256=wd["weights_sha256"], labels_sha256=wd["labels_sha256"],
                    # The cache-free R4 loader observes no HF revision. The
                    # immutable manifest and all seven file pins were checked.
                    preprocess=dict(revision=None)),
        detectors=[dict(name=name, kind="yolo", confidence=.35, classes=[0],
                        **manifest["detectors"][name.lower()]) for name in ("Person", "Face")]))
    workspace = Memory(2 << 30, 4 << 30)
    settings = dict(device="cuda", wd_models={_WD: models / "wd" / _WD},
                    yolo_models={d["model_path"]: models / "yolo" / d["model_path"]
                                 for d in profile["detectors"]})
    plan = Plan(PROTOCOL, secrets.token_hex(16), 1, "tag", "ordinary", None,
                (entry.commitment,), schedule((entry,)), digest([profile]), LIMITS,
                version_pin(settings, workspace, schema=V2), wd["labels_sha256"])
    config = dict(session_id=plan.session_id, generation=1, device="cuda", directory=str(work / "server"),
                  wd_models=str(models / "wd"), yolo_models=str(models / "yolo"),
                  workspace=asdict(workspace), entries=[asdict(entry)], profile=profile)
    return config, Inference(plan, (entry,), (profile,)), jpeg


def _preflight(config):
    from wdv3_server import runtime
    from wdv3_server.manifest import Memory

    try:
        available = runtime.available()
    except (ValueError, OSError, IndexError, OverflowError):
        return "cgroup_available"
    try:
        available.admit(Memory(config["workspace"]["ram"], 0))
    except MemoryError:
        return "preflight_memory"
    return None


def _request(child, port, token, path, *, method="GET", headers=None, body=None, expected=200):
    import psutil

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.connect()
        conn.auto_open = False
        # Verify the accepted end of this exact connection before disclosing anything.
        peer, local = conn.sock.getpeername(), conn.sock.getsockname()
        deadline = time.monotonic() + 3
        while True:
            _check(child.poll() is None and time.monotonic() < deadline)
            sockets = psutil.Process(child.pid).net_connections(kind="tcp4")
            if any(s.laddr == peer and s.raddr == local and s.status == "ESTABLISHED" for s in sockets):
                break
            time.sleep(.025)
        _check(child.poll() is None)
        fields = dict(headers or {})
        if token:
            fields["Authorization"] = "Bearer " + token
        conn.request(method, "/v1/" + path, body=body, headers=fields)
        with conn.getresponse() as response:
            _check(response.status == expected)
            data = response.read(4097)
            _check(len(data) <= 4096)
            if expected == 200:
                return json.loads(data)
    finally:
        conn.close()


def _archive(spec, job, envelope, work):
    from wdv3_server import runtime
    from wdv3_server.archive_stream import PodRecords, V2
    from wdv3_server.contract import accept_result, is_hex
    from wdv3_server.manifest import Memory

    link = accept_result(spec.plan, job, envelope, lambda plan, result: result)
    _check(set(link) == {"schema", "archive", "size", "sha256"} and link["schema"] == V2
           and link["archive"] == spec.plan.sha256 and is_hex(link["sha256"], 64)
           and type(link["size"]) is int and 0 < link["size"] <= 128 << 20)
    path = work / "server" / (spec.plan.sha256 + ".jsonl")
    records = PodRecords(path, spec, link["sha256"], link["size"],
                         lambda n: runtime.available().admit(Memory(n, 0)))
    _, row, tail = records.records()
    entry, = spec.entries
    _check(row["identity"]["ref"] == entry.ref and row["identity"]["image_sha256"] == entry.image_sha256)
    _evidence(row, tail)


def _evidence(row, tail):
    counts, = tail["counters"]
    stages = [a for a in row["stages"] if a["status"] == "computed"]
    _check(counts["wd_load"] == 1 and counts["wd_inference"] >= 1
           and counts["yolo_load"] == counts["yolo_inference"] == 2
           and sum(a["stage"] == "wd_full" for a in stages) == 1
           and {a["source"] for a in stages if a["stage"] == "yolo_geometry"} == {"Person", "Face"})


def _stop(child, *, started):
    try:
        child.stdin.close()
        code = child.wait(timeout=30)
        if started:
            _check(code == 0 and not child.stdout.read(1))
    finally:
        child.stdout.close()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def _timeout(*_):
    raise TimeoutError


def run():
    stage = "setup"
    try:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        for name in ("app", "models", "work"):
            parser.add_argument("--" + name, type=Path, required=True)
        args = parser.parse_args()
        _check(sys.platform == "linux" and sys.flags.isolated and sys.flags.dont_write_bytecode)
        app, models, work = args.app, args.models, args.work
        for path in (app, models, work.parent):
            _check(path.resolve(strict=True) == path and path.is_dir())
        _check(work.name not in ("", "..") and not any(work.is_relative_to(p) for p in (app, models)))
        os.umask(0o077)
        work.mkdir(mode=0o700)
        os.chdir(work)
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(600)
        stage = "pins"
        manifest = _pins(app, models)
        stage = "plan"
        sys.path.insert(0, str(app))
        config, spec, jpeg = _plan(models, work, manifest)
        from wdv3_server.contract import is_hex
        plan = spec.plan
        token = secrets.token_hex(32)
        refusal = _preflight(config)
        if refusal:
            return dict(success=False, stage=refusal)
        stage = "startup"
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
               if k in os.environ}
        env.update(HOME=str(work), TMPDIR=str(work), YOLO_CONFIG_DIR=str(work / "yolo"),
                   HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        child = subprocess.Popen([sys.executable, "-EsB", "-m", "wdv3_server.standalone", "local"],
                                 cwd=app, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
        try:
            child.stdin.write(_wire(dict(token=token, config=config)) + b"\n")
            child.stdin.flush()
            try:
                line = child.stdout.readline(4097)
            except TimeoutError:
                return dict(success=False, stage="startup_timeout")
            if not line:
                return dict(success=False, stage="startup_exit")
            if line in _REFUSALS:
                return dict(success=False, stage=_REFUSALS[line])
            _check(len(line) <= 4096 and line.endswith(b"\n"))
            ready = json.loads(line)
            port, journal = ready["port"], ready["journal_id"]
            _check(type(port) is int and 0 < port <= 65535 and is_hex(journal))
            identity = dict(session_id=plan.session_id, generation=1, journal_id=journal)
            _check(_wire(ready) == _wire(dict(identity, pid=child.pid, port=port, device="cuda",
                                               versions_sha256=plan.versions_sha256, plan_sha256=plan.sha256)))

            def request(path, **kwargs):
                return _request(child, port, token, path, **kwargs)

            stage = "auth"
            _request(child, port, None, "health", expected=401)
            stage = "health"
            _check(_wire(request("health")) == _wire(dict(identity, protocol=plan.protocol, ready=True)))
            stage = "upload"
            request("inputs/" + spec.entries[0].ref, method="PUT", expected=204, body=jpeg,
                    headers={"X-Plan-Sha256": plan.sha256, "Content-Type": "image/jpeg"})
            stage = "submit"
            status = request("jobs", method="POST", body=_wire(plan.request(journal)),
                             headers={"Idempotency-Key": secrets.token_hex(16), "Content-Type": "application/json"})
            job = status["job_id"]
            _check(is_hex(job))
            stage = "inference"
            while status["state"] in ("queued", "running"):
                time.sleep(.5)
                status = request("jobs/" + job)
                _check(status["job_id"] == job)
            _check(status["state"] == "completed" and status["completed"] == status["total"] == 1)
            stage = "result"
            envelope = request("jobs/" + job + "/result")
            stage = "archive"
            _archive(spec, job, envelope, work)
        finally:
            signal.alarm(0)
            try:
                _stop(child, started=stage != "startup")
            except Exception:
                stage = "shutdown"
                raise
        stage = "shutdown"
        _check(not os.path.lexists(work / "server" / "models"))
        return _SUCCESS.copy()
    except (Exception, SystemExit):
        return dict(success=False, stage=stage)


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "wb") as output, open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        message = run()
        output.write(_wire(message) + b"\n")
    raise SystemExit(0 if message["success"] else 1)
