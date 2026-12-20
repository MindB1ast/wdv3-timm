"""Operator SSH protocol: python -m wdv3_server.tenant_series (Linux, no PTY).

Use a pinned SSH host, verified offline bundle and private state directory.
Before launch, for each approved Plan create a fresh 0700 <directory>/<plan.sha256>
and call journal.initialize(folder / "jobs.sqlite", (plan,), grants) there.
Both databases must be present. Never retry a claimed slot, even after EOF.

UTF-8 JSON lines, one request per ACK. First line <=4 MiB within 30 s:
  {directory,wd_models,yolo_models,device:"cuda",workspace:{ram,vram},profile,
   max_entries,max_bytes,deadline,slots:[{plan,entries,grants,journal_id,token,until}]}
Paths are absolute operator roots as in standalone. Plan and Original use asdict;
profile is normalized, grants authorize exactly one Plan, token is fresh 64
lowercase hex. 1..256 upload-only slots. Unix seconds (integers): nondecreasing
untils ending at deadline, at most 24 h. Replies always include pid and state:
  bootstrap -> started + port (127.0.0.1:8189), series_sha256 = digest(bootstrap)
  {"action":"warm"} -> warm + device, versions_sha256, vocabulary_sha256
  {"action":"activate","index":0,"plan_sha256":"...","journal_id":"..."}
    -> active + index, port, device, versions_sha256 and Plan.request fields
  {"action":"close"} -> closed (after cleanup; also check exit 0)
Check PID and all pins, then authenticated health via SSH loopback before upload.
Operator Window.execute must confirm verified import before sending the next
activate. The server verifies completion, witness and archive, not local import.
Activate in order, close at any point. Commands
<=4096 bytes; allow 300 s for startup/warm/activation, 30 s for teardown.
First warm/activate request within 60 s of ACK; subsequent commands before
current until. First until also bounds startup and warm. EOF, timeout or
protocol error terminates without a success ACK.
Warm allocates the owner and validates CUDA; real loads belong to inference.
No provider actions. Process exit is not evidence of provider Stop.
"""
import asyncio
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import signal
import sqlite3
import stat
import sys
import time

from . import cuda_service, runtime, standalone
from .archive_stream import V2
from .contract import Plan, accept_result, authorize, digest, is_hex, require
from .inference import Inference, create_tag_app, version_pin
from .journal import binding_path
from .manifest import Memory, Original
from .resident_models import ResidentModels

PORT = 8189


def decode(line, limit):
    require(len(line) <= limit and line.endswith(b"\n"))
    data = json.loads(line.decode("utf-8"), object_pairs_hook=standalone._unique,
                      parse_constant=standalone._invalid_constant)
    require(type(data) is dict)
    return data


def _pristine(root, path, slot):
    folder = standalone._directory(path.parent)
    runtime.private_directory(folder)
    runtime.same_storage(root, folder)
    witness = binding_path(path)
    require(set(folder.iterdir()) == {path, witness})
    expected = (slot["journal_id"], digest(slot["grants"]))
    pins = []
    for file, table in ((path, "jobs"), (witness, "bindings")):
        pins.append(standalone._source(folder, file))
        with file.open("rb") as stream:
            standalone._check_open_file(folder, file, stream, pins[-1])
        with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            require(db.execute("SELECT * FROM identity LIMIT 2").fetchall() == [expected])
            require(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None)
    return pins


class Series:
    def __init__(self, config):
        from manager.optimizer_contract import validate_profile

        require(set(config) == {"directory", "wd_models", "yolo_models", "device", "workspace",
                                "profile", "max_entries", "max_bytes", "deadline", "slots"})
        require(config["device"] == "cuda" and type(config["slots"]) is list
                and 1 <= len(config["slots"]) <= 256)
        require(all(type(config[k]) is int and config[k] > 0
                    for k in ("max_entries", "max_bytes", "deadline")))
        self.config = config
        self.workspace = Memory(**config["workspace"])
        require(self.workspace.ram and self.workspace.vram)
        self.root = standalone._directory(Path(config["directory"]))
        self.root_pin = runtime.directory_identity(self.root)
        runtime.private_directory(self.root)
        for key in ("wd_models", "yolo_models"):
            standalone._directory(Path(config[key]))
        self.profile = validate_profile(config["profile"])
        self.slots = []
        journals, tokens, images, refs = set(), set(), set(), set()
        now = time.time()
        until = 0
        require(now < config["deadline"] <= now + 86400)
        for slot in config["slots"]:
            require(type(slot) is dict and set(slot) == {
                "plan", "entries", "grants", "journal_id", "token", "until"})
            require(type(slot["until"]) is int and slot["until"] > now and slot["until"] >= until)
            until = slot["until"]
            require(is_hex(slot["journal_id"]) and slot["journal_id"] not in journals
                    and is_hex(slot["token"], 64) and slot["token"] not in tokens)
            journals.add(slot["journal_id"])
            tokens.add(slot["token"])
            row = slot["plan"]
            require(type(row) is dict and type(row["inputs"]) is list and type(row["ends"]) is list)
            plan = Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"])))
            require(plan.role == "tag" and type(slot["entries"]) is list)
            authorize((plan,), slot["grants"])
            entries = tuple(Original(**e) for e in slot["entries"])
            spec = Inference(plan, entries, (self.profile,))
            for entry in entries:
                require(entry.cdn_md5 is None and entry.image_sha256 not in images and entry.ref not in refs)
                images.add(entry.image_sha256)
                refs.add(entry.ref)
            if self.slots:
                require(plan.versions_sha256 == self.first.versions_sha256
                        and plan.vocabulary_sha256 == self.first.vocabulary_sha256)
            else:
                self.first = plan
            path = self.root / plan.sha256 / "jobs.sqlite"
            self.slots.append((spec, path, _pristine(self.root, path, slot)))
        require(until == config["deadline"])
        self.until = config["slots"][0]["until"]
        self.index = self.requests = 0
        self.active = self.owner = None
        self.accepting = False
        self.monitor = standalone.LowRamMonitor()

    def available(self):
        self.monitor.preflight()
        return standalone._cuda_memory()

    def snapshot_pin(self):
        standalone._directory(self.root)
        require(runtime.directory_identity(self.root) == self.root_pin)
        private = self.root / "models"
        wd = private / "wd"
        detectors = set(self.settings["yolo_models"].values())
        leaves = {wd / name for name in standalone._WD_FILES} | detectors
        directories = {parent for leaf in leaves for parent in leaf.parents
                       if parent.is_relative_to(private)}
        pins = {}

        def visit(path, parent_fd=None):
            # Linux: enumerate only opened directories; never follow a replaced
            # component between checking its type and descending into it.
            with ExitStack() as stack:
                fd = None
                if os.name == "posix":
                    flags = os.O_NOFOLLOW | (os.O_RDONLY | os.O_DIRECTORY
                                             if path in directories else os.O_PATH)
                    fd = os.open(path.name, flags, dir_fd=parent_fd)
                    stack.callback(os.close, fd)
                    info = os.fstat(fd)
                else:
                    info = standalone._plain(path)
                if path in directories:
                    require(stat.S_ISDIR(info.st_mode) and info.st_ino)
                    pins[path] = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
                    with os.scandir(fd if fd is not None else path) as children:
                        for item in children:
                            child = path / item.name
                            require(child in directories or child in leaves)
                            visit(child, fd)
                else:
                    pins[path] = standalone._identity(info)
                named = (os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
                         if parent_fd is not None else standalone._plain(path))
                require(os.path.samestat(info, named) and info.st_ctime_ns == named.st_ctime_ns)

        if os.name == "posix":
            root_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                info = os.fstat(root_fd)
                require((info.st_dev, info.st_ino) == self.root_pin[:2])
                visit(private, root_fd)
            finally:
                os.close(root_fd)
        else:
            visit(private)
        files = leaves.intersection(pins)
        require(detectors <= files and {wd / "config.json", wd / "selected_tags.csv"} <= files
                and any(wd / name in files for name in cuda_service._WD_WEIGHTS))
        # Optional nested paths are allowed only as ancestors of present files.
        require(all(any(p.is_relative_to(d) for p in files) for d in directories.intersection(pins)))
        return pins

    def verify(self):
        import torch

        require(self.snapshot_pin() == self.model_pin)
        self.available().admit(self.workspace)
        probe = torch.empty(1, device="cuda").device
        require(probe.type == self.settings["device"] == "cuda")
        if self.owner is None:
            self.device = probe
        require(probe == self.device)
        cuda_service._check_profiles((self.profile,), self.settings["wd_models"],
                                     self.settings["yolo_models"], self.first,
                                     self.first.vocabulary_sha256)
        require(version_pin(self.settings, self.workspace, schema=V2) == self.first.versions_sha256)
        require(self.snapshot_pin() == self.model_pin)
        self.available().admit(self.workspace)

    def warm(self, lifetime):
        require(self.owner is None and time.time() < self.until)
        self.available().admit(self.workspace)
        self.settings = standalone._settings(self.config, self.profile, self.root, lifetime)
        self.model_pin = self.snapshot_pin()
        self.verify()
        require(time.time() < self.until)
        self.owner = ResidentModels(role="tag", device="cuda", max_entries=self.config["max_entries"],
                                    max_bytes=self.config["max_bytes"])
        lifetime.callback(self.owner.close)
        return dict(state="warm", device="cuda", versions_sha256=self.first.versions_sha256,
                    vocabulary_sha256=self.first.vocabulary_sha256)

    async def retire(self, *, advance=False):
        self.accepting = False
        if self.active is None:
            return
        queue = self.active.state.journal
        if advance:
            require(not self.requests and time.time() < self.until)
            plan = self.slots[self.index - 1][0].plan
            with queue.transaction() as db:
                rows = db.execute("SELECT id,plan,state,completed,total FROM jobs LIMIT 2").fetchall()
                require(len(rows) == 1 and tuple(rows[0])[1:] == (
                    plan.sha256, "completed", len(plan.inputs), len(plan.inputs)))
                queue._reconcile(db)
                job = rows[0]["id"]
            encoded = queue.read(job, result=True)
            envelope = json.loads(encoded, object_pairs_hook=standalone._unique,
                                  parse_constant=standalone._invalid_constant)
            accept_result(plan, job, envelope, queue.acceptance)
            require(time.time() < self.until)
        else:
            while self.requests:
                await asyncio.sleep(.02)
        self.active = None
        try:
            if not advance:
                with queue.transaction() as db:
                    job = db.execute("SELECT id FROM jobs").fetchone()
                if job:
                    queue.read(job[0], cancel=True)
        finally:
            await self.context.__aexit__(None, None, None)
        require(queue.stop.is_set() and not queue.broken and not self.owner.snapshot()["active"])

    async def activate(self, command, *, arm=None):
        started = time.monotonic()
        self.accepting = False
        require(self.owner is not None and self.index < len(self.slots))
        spec, path, pins = self.slots[self.index]
        plan = spec.plan
        slot = self.config["slots"][self.index]
        journal = slot["journal_id"]
        require(type(command.get("index")) is int and command == dict(
            action="activate", index=self.index, plan_sha256=plan.sha256, journal_id=journal))
        await self.retire(advance=True)
        self.until = slot["until"]
        if arm is not None:
            remaining = 300 - (time.monotonic() - started)
            require(remaining > 0)
            arm(remaining, self.until)
        require(time.time() < slot["until"])
        self.verify()
        runtime.check_space(path.parent, sum(e.size for e in spec.entries))
        require(_pristine(self.root, path, slot) == pins and time.time() < slot["until"])
        # Exclusive, permanent claim even when startup fails before the first POST.
        (path.parent / ".claimed").touch(mode=0o600, exist_ok=False)
        app = create_tag_app(spec=spec, path=path, token=slot["token"], journal_id=journal,
                             grants=slot["grants"], available=self.available, directory=path.parent / "export",
                             settings=self.settings, workspace=self.workspace, schema=V2, resident=self.owner)
        queue = app.state.journal
        require(list(queue.plans) == [plan.sha256] and queue.identity == (journal, digest(slot["grants"])))
        queue.fresh_only = True
        self.context = app.router.lifespan_context(app)
        require(time.time() < slot["until"])
        await self.context.__aenter__()
        self.active = app
        self.index += 1
        require(time.time() < self.until)
        return dict(state="active", index=self.index - 1, port=PORT, device="cuda",
                    versions_sha256=plan.versions_sha256, **plan.request(journal))

    async def http(self, scope, receive, send):
        from starlette.responses import Response

        if not self.accepting or time.time() >= self.until:
            return await Response(status_code=503)(scope, receive, send)
        self.requests += 1
        try:
            await self.active(scope, receive, send)
        finally:
            self.requests -= 1


async def _serve(series, reader, reply, lifetime, arm):
    import uvicorn

    class Server(uvicorn.Server):
        closed = False
        pending = None

        def handle_exit(self, sig, frame):
            self.should_exit = True
            if self.pending is not None:
                self.pending.cancel()

        async def main_loop(self):
            try:
                require(self.servers[0].sockets[0].getsockname() == ("127.0.0.1", PORT))
                arm(60, series.until)
                reply(state="started", port=PORT, series_sha256=digest(series.config))
                while not self.should_exit:
                    self.pending = asyncio.create_task(reader.readline())
                    try:
                        command = decode(await self.pending, 4096)
                    finally:
                        self.pending = None
                    series.accepting = False
                    if command == {"action": "close"}:
                        self.closed = True
                        break
                    arm(300, series.until)
                    if command == {"action": "warm"}:
                        response = series.warm(lifetime)
                        arm(60, series.until)
                    else:
                        response = await series.activate(command, arm=arm)
                        arm(None, series.until)
                    require(not self.should_exit)
                    reply(**response)
                    series.accepting = series.active is not None
            finally:
                try:
                    arm(30, series.until)
                finally:
                    await series.retire()

    config = uvicorn.Config(series.http, host="127.0.0.1", port=PORT, workers=1, lifespan="off",
                            interface="asgi3", proxy_headers=False, access_log=False, log_config=None, ws="none")
    server = Server(config)
    await server.serve()
    require(server.started and server.closed)


async def _run(control, output):
    def reply(**fields):
        output.write((json.dumps(dict(pid=os.getpid(), **fields), separators=(",", ":")) + "\n").encode())
        output.flush()

    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(30)
    reader = asyncio.StreamReader(limit=4096)
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), control)
    try:
        # No pipelining. Keep the stream's read-ahead small even during bootstrap.
        line = bytearray()
        while not line.endswith(b"\n"):
            chunk = await reader.read(65536)
            require(chunk and len(line) + len(chunk) <= standalone._LIMIT)
            line.extend(chunk)
        config = decode(line, standalone._LIMIT)
        del line
        start, wall = time.monotonic(), time.time()

        def arm(seconds, until=None):
            end = min(config["deadline"], until if until is not None else config["deadline"])
            left = min(end - time.time(), end - wall - (time.monotonic() - start))
            require(left > 0)
            signal.setitimer(signal.ITIMER_REAL, min(left, seconds) if seconds else left)

        arm(300, config["slots"][0]["until"])
        series = Series(config)
        with ExitStack() as lifetime:
            await _serve(series, reader, reply, lifetime, arm)
        reply(state="closed")
    finally:
        transport.close()


def main():
    if sys.platform != "linux" or os.geteuid() == 0 or len(sys.argv) != 1:
        return 2
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    with os.fdopen(os.dup(0), "rb", buffering=0) as control, os.fdopen(os.dup(1), "wb") as output:
        with open(os.devnull, "r+b") as sink:
            for fd in (0, 1, 2):
                os.dup2(sink.fileno(), fd)
        try:
            asyncio.run(_run(control, output))
        except (Exception, SystemExit, asyncio.CancelledError):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
