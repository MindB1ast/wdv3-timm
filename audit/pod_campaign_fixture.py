"""Synthetic prepare benchmark only; no protected data or OS isolation claim.

Parent: with campaign_fixture() as fixture, pass fixture.entries, server_pid=
fixture.pid and env=fixture.env to audit.pod_client_memory.run_campaign.
For the 1 MP control only, use campaign_fixture(small=True) and pass
require_50mp=fixture.require_50mp to run_campaign. No automatic fallback.
Child: prepare_inputs(load_inputs_json(inputs), run_id) returns the wire envelope.
Parent: fixture.stop(), then fixture.verify(count, run_id) before context exit.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import secrets
import socket
import sqlite3
import struct
import tempfile
import threading
import time
import zlib
from contextlib import closing, contextmanager
from pathlib import Path

from audit.pod_client_memory import InputEntry, campaign_scenarios, validate_inputs
from wdv3_server import journal, manifest, receipts
from wdv3_server.contract import PROTOCOL, Plan, accept_result, digest, is_hex, require

_ENV = "WDV3_SYNTHETIC_PREPARE"
_HOST = "127.0.0.1"
_SIZE = (10000, 5000)
_CONTROL_SIZE = (1000, 1000)


def _jpeg(stream, width, height):
    """Baseline grayscale: zero DC difference and EOB, each coded by one zero bit."""
    def segment(marker, data):
        stream.write(struct.pack(">BBH", 255, marker, len(data) + 2) + data)

    stream.write(b"\xff\xd8")
    segment(0xdb, b"\0" + b"\1" * 64)
    segment(0xc0, struct.pack(">BHHBBBB", 8, height, width, 1, 1, 0x11, 0))
    table = b"\1" + bytes(16)  # 16 code counts and one symbol (0)
    segment(0xc4, b"\0" + table + b"\x10" + table)
    segment(0xda, bytes((1, 1, 0, 0, 63, 0)))
    blocks = (width // 8) * (height // 8)
    whole, tail = divmod(blocks, 4)
    chunk = bytes(8192)
    while whole:
        n = min(len(chunk), whole)
        stream.write(chunk[:n])
        whole -= n
    if tail:
        stream.write(bytes([(1 << (8 - 2 * tail)) - 1]))
    stream.write(b"\xff\xd9")


def _color(index):
    return bytes((index, 255 - index, index ^ 85)) if index else b"\x80" * 3


def _png(index, width, height):
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = (b"\0" + _color(index) * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows, 0)) + chunk(b"IEND", b""))


def _inputs(root, *, small=False):
    jpeg_size = _CONTROL_SIZE if small else _SIZE
    for i in range(100):
        width, height = (32 + i, 48) if i else jpeg_size
        ref = digest(["synthetic-prepare-v1", i])[:32]
        path = root / (ref + (".png" if i else ".jpg"))
        with path.open("xb") as stream:
            if i:
                stream.write(_png(i, width, height))
            else:
                _jpeg(stream, width, height)
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(65536), b""):
                sha.update(block)
        yield InputEntry(ref, path.stat().st_size, width, height,
                         "PNG" if i else "JPEG", path, sha.hexdigest())


def _pixel_hash(index, entry):
    # Independent oracle from the generator's colors, without an image decoder.
    sha = hashlib.sha256(b"optimizer-rgba-v1\0" + struct.pack(">II", entry.width, entry.height))
    row = (_color(index) + b"\xff") * entry.width
    for _ in range(entry.height):
        sha.update(row)
    return sha.hexdigest()


def _originals(entries):
    return tuple(manifest.Original(e.ref, e.sha256, e.size, {"JPEG": "jpg", "PNG": "png"}[e.format],
                                   e.width, e.height) for e in entries)


def _spec(entries):
    originals = _originals(entries)
    # Synthetic challenge pins, deliberately not a deployment attestation.
    challenge = receipts.Challenge(secrets.token_hex(16), *(
        digest(["synthetic", name]) for name in ("node", "code", "versions", "isolation", "env")))
    plan = Plan(PROTOCOL, secrets.token_hex(16), 1, "prepare", "unassigned", None,
                tuple(e.commitment for e in originals), manifest.schedule(originals),
                digest("synthetic-profile"), manifest.LIMITS, challenge.commitment, digest([]))
    return receipts.Preparation(plan, originals, challenge)


def _grants(plan):
    return dict(protocol=plan.protocol, session_id=plan.session_id, generation=plan.generation,
                role=plan.role, plans=[plan.sha256])


def _serve(pipe, configs):
    """One sibling process, distinct listeners, tokens and journals for 1 and 100."""
    import psutil
    import uvicorn
    from wdv3_server import prepare, runtime

    servers = []
    endpoints = {}
    try:
        for name, (path, spec, key) in configs.items():
            plan = spec.plan
            grants = _grants(plan)
            jid = journal.initialize(path, (plan,), grants)
            token = secrets.token_hex(32)
            app = prepare.create_prepare_app(
                path=path, token=token, journal_id=jid, spec=spec, key=key,
                runtime=spec.challenge, grants=grants, available=runtime.available)
            server = uvicorn.Server(uvicorn.Config(
                app, host=_HOST, port=0, log_config=None, access_log=False,
                proxy_headers=False, ws="none", loop="asyncio", lifespan="on"))
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((_HOST, 0))
            endpoints[name] = dict(port=sock.getsockname()[1], token=token,
                                   request=plan.request(jid), node=spec.challenge.node_sha256)
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
            servers.append((name, server, thread, sock, app.state.journal))
            thread.start()
        while not all(server.started for _, server, *_ in servers):
            if any(not thread.is_alive() for _, _, thread, *_ in servers):
                raise RuntimeError("prepare startup failed")
            time.sleep(.01)
        pipe.send(dict(pid=os.getpid(), created=psutil.Process().create_time(), endpoints=endpoints))
        require(pipe.recv() == "stop")
        # Snapshot inside the server's exclusive transaction. The parent compares
        # this private-channel witness with the on-disk records after shutdown.
        witnesses = {}
        for name, _, _, _, queue in servers:
            with queue.transaction() as db:
                witnesses[name] = [tuple(row) for row in db.execute(
                    "SELECT id,token_key,plan,state,completed,total,result FROM jobs")]
        pipe.send(witnesses)
    finally:
        for _, server, *_ in servers:
            server.should_exit = True
        for _, _, thread, sock, _ in servers:
            thread.join()
            sock.close()
        pipe.close()


class CampaignFixture:
    def __init__(self, root, entries, process, pipe, configs, ready, *, small):
        self.root = root
        self.entries = entries
        self.small = small
        self.require_50mp = not small
        self.pid = ready["pid"]
        self.journals = {name: path for name, (path, _, _) in configs.items()}
        self.env = {_ENV: json.dumps(dict(ready, input_root=str(root)))}
        self._process = process
        self._pipe = pipe
        self._configs = configs
        self._endpoints = ready["endpoints"]
        self._stop_requested = False
        self._witnesses = None

    def stop(self):
        if self._stop_requested:
            return
        # A failed send or timeout leaves delivery unknown. Never retry on exit.
        self._stop_requested = True
        self._pipe.send("stop")
        if not self._pipe.poll(30):
            raise TimeoutError("prepare snapshot")
        witnesses = self._pipe.recv()
        self._process.join(30)
        if self._process.exitcode != 0:
            raise RuntimeError("prepare shutdown failed")
        self._witnesses = witnesses

    def verify(self, count, run_id):
        """Return the authenticated server envelope, independent of client files."""
        if self._witnesses is None:
            raise RuntimeError("stop the server before reading its journal")
        name = str(count)
        path, spec, key = self._configs[name]
        plan = spec.plan
        require(is_hex(run_id))
        jid = self._endpoints[name]["request"]["journal_id"]
        identity = [(jid, digest(_grants(plan)))]

        def read(source, query):
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
                require(db.execute("SELECT journal,grants FROM identity").fetchall() == identity)
                return db.execute(query).fetchall()

        jobs = read(path, "SELECT id,token_key,plan,state,completed,total,result FROM jobs")
        require(jobs == self._witnesses[name] and len(jobs) == 1)
        job, bound, pin, state, completed, total, raw = jobs[0]
        require((bound, pin, state, completed, total) ==
                (run_id, plan.sha256, "completed", len(spec.entries), len(spec.entries)))
        bindings = read(journal.binding_path(path), "SELECT id,token_key,plan,consumed FROM bindings")
        require(bindings == [(job, run_id, pin, 1)])
        envelope = json.loads(raw)
        verified = accept_result(plan, job, envelope, lambda _, result: receipts.verify(spec, result, key))
        for i, (entry, frame) in enumerate(zip(spec.entries, verified["frames"])):
            require((frame["width"], frame["height"]) == (entry.width, entry.height))
            require(frame["pixel_sha256"] == _pixel_hash(i, entry))
        return envelope


@contextmanager
def _on_exit(cleanup):
    """Keep the original failure visible even if a later cleanup step fails."""
    try:
        yield
    except BaseException as primary:
        try:
            cleanup()
        except Exception as secondary:
            primary.add_note(f"Campaign cleanup failed: {secondary!r}")
        raise
    else:
        cleanup()


def _reap(process):
    if process.is_alive():
        process.kill()
    process.join(timeout=5)
    if process.is_alive():
        raise TimeoutError("prepare process cleanup")
    process.close()


@contextmanager
def campaign_fixture(*, small=False):
    """Run 1/100 with a 50 MP JPEG by default; small=True is a 1 MP control only."""
    if type(small) is not bool:
        raise TypeError("small must be a boolean")
    temp = tempfile.TemporaryDirectory(prefix="pod-synthetic-")
    with _on_exit(temp.cleanup):
        root = Path(temp.name).resolve()
        entries = tuple(_inputs(root, small=small))
        scenarios = campaign_scenarios(entries, require_50mp=not small)
        configs = {name: (root / f"prepare-{name}.sqlite", _spec(subset), secrets.token_bytes(32))
                   for name, subset in scenarios.items()}
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_serve, args=(child, configs))
        with _on_exit(parent.close), _on_exit(child.close):
            process.start()
            with _on_exit(lambda: _reap(process)):
                child.close()
                if not parent.poll(60):
                    raise TimeoutError("prepare startup")
                ready = parent.recv()
                require(ready["pid"] == process.pid)
                fixture = CampaignFixture(root, entries, process, parent, configs, ready, small=small)
                with _on_exit(fixture.stop):
                    yield fixture


def _transport(ready, endpoint):
    import psutil
    from manager.pod_loopback import LoopbackTransport

    process = psutil.Process(ready["pid"])
    address = (_HOST, endpoint["port"])

    def verify(sock=None, *, deadline):
        while time.monotonic() < deadline:
            require(process.create_time() == ready["created"] and process.is_running())
            connections = process.net_connections(kind="tcp4")
            require(any(c.laddr == address and c.status == psutil.CONN_LISTEN for c in connections))
            if sock is None:
                return
            require(sock.getpeername() == address)
            if any(c.laddr == address and c.raddr == sock.getsockname()
                   and c.status == psutil.CONN_ESTABLISHED for c in connections):
                return
            time.sleep(.01)
        raise TimeoutError("prepare listener ownership")

    return LoopbackTransport(port=address[1], token=endpoint["token"],
                             node=endpoint["node"], verify=verify)


def prepare_inputs(entries, run_id, *, timeout=180):
    """Measured client: stream originals and use run_id as the journal idempotency key."""
    from manager.pod_transport import CHUNK

    require(is_hex(run_id))
    entries = validate_inputs(entries)
    ready = json.loads(os.environ[_ENV])
    endpoint = ready["endpoints"][str(len(entries))]
    root = Path(ready["input_root"])
    for i, entry in enumerate(entries):
        ref = digest(["synthetic-prepare-v1", i])[:32]
        expected = root / (ref + (".png" if i else ".jpg"))
        require(entry.ref == ref and entry.path == expected and expected.resolve(strict=True) == expected)
    transport = _transport(ready, endpoint)
    request = endpoint["request"]
    pin = request["plan_sha256"]
    deadline = time.monotonic() + timeout
    for entry in entries:
        with entry.path.open("rb") as stream:
            transport.put(entry.ref, pin, entry.size, iter(lambda: stream.read(CHUNK), b""), deadline)
    status = transport.request("POST", "/v1/jobs", json.dumps(request).encode(), run_id)
    job = status["job_id"]
    url = "/v1/jobs/" + job
    while status["state"] in ("queued", "running"):
        if time.monotonic() >= deadline:
            raise TimeoutError("prepare job")
        time.sleep(.05)
        status = transport.request("GET", url)
    require(status == dict(job_id=job, state="completed", completed=len(entries), total=len(entries)))
    envelope = transport.request("GET", url + "/result")
    require(envelope["job_id"] == job and envelope["plan_sha256"] == pin)
    result = envelope["result"]
    require(result["plan_sha256"] == pin and result["schema"] == receipts.SCHEMA)
    require(len(result["frames"]) == len(entries))
    for frame, entry in zip(result["frames"], entries):
        require(is_hex(frame["pixel_sha256"], 64))
        require(frame == dict(ref=entry.ref, image_sha256=entry.sha256, size=entry.size,
                              format=entry.format, width=entry.width, height=entry.height,
                              pixel_sha256=frame["pixel_sha256"], status="verified"))
    return envelope
