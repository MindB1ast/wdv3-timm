"""Server-side fixtures for the synthetic 4.1 campaign. Never use real inputs.

The test substitutes model forwards, environment measurements and a private
file handoff for archive transport. Loopback processes do not attest OS ACLs.
"""
import hashlib
import json
import multiprocessing
import os
import secrets
import socket
import threading
import time
from contextlib import contextmanager, ExitStack
from unittest.mock import Mock, patch


@contextmanager
def child(target, *args):
    """Use spawn even on Linux: no inherited imports, open catalogs or mocks."""
    ctx = multiprocessing.get_context("spawn")
    parent, remote = ctx.Pipe()
    process = ctx.Process(target=target, args=(remote, *args))
    with parent, remote:
        process.start()
        remote.close()
        try:
            def receive(timeout=90):
                if not parent.poll(timeout):
                    raise TimeoutError(target.__name__)
                pid, value = parent.recv()
                if pid != process.pid or pid == os.getpid():
                    raise AssertionError("wrong process")
                return value

            yield parent, receive, process
            process.join(30)
            if process.exitcode != 0:
                raise AssertionError(f"{target.__name__}: exit {process.exitcode}")
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)
            process.close()


def _check_server_process():
    from audit import pod_client_memory as memory

    if memory._guard_recorder is not None or os.environ.get(memory.GUARD_ENV) == "1":
        raise AssertionError("Manager guard leaked into a server process")


def _fixture(stack):
    from wdv3_server.test_inference import InferenceTest

    stack.callback(InferenceTest.doClassCleanups)
    InferenceTest.setUpClass()
    fixture = InferenceTest()
    stack.callback(fixture.doCleanups)
    fixture.setUp()
    return fixture


def seed(pipe, root):
    """Invent the inputs and prior history; no candidate pixel facts go to Manager."""
    _check_server_process()
    from audit.pod_campaign_fixture import _png
    from audit.test_pod_seal import md5, png
    from manager import optimizer_data as data
    from manager.catalog import Catalog
    from manager.optimizer_contract import digest
    from manager.pod_metrics import label_sha256
    from manager.pod_preparation_groups import Candidate, Inventory, Post, Prior, inventory_receipt
    from Scripts.optimizer_versions import observed_versions
    from wdv3_server.archive_stream import V2
    from wdv3_server.inference import version_pin
    from wdv3_server.manifest import Original

    pilots = [png(i, "blind") for i in range(1, 5)]
    hashes = [hashlib.sha256(raw).hexdigest() for raw in pilots]
    with patch.object(data, "REVEALED_PILOT_IMAGE_SHA256", frozenset(hashes)):
        with Catalog(root / "trusted").open(True) as db:
            data.register_pilot_pixels(db, pilots)
    posts, prior, candidates = [], [], []
    for i in range(1, 15):
        raw = png(i, "original")
        ident = data.image_identity(raw)
        prior.append(Prior(md5(raw), ident["image_sha256"], ident["pixel_sha256"],
                           i if i <= 12 else None, hashes[i - 1] if i <= 4 else None))
        if i <= 12:
            posts.append(Post(i, None, md5(raw)))

    def save(raw):
        sha = hashlib.sha256(raw).hexdigest()
        with (root / sha).open("xb") as stream:
            stream.write(raw)
        return Original(secrets.token_hex(16), sha, len(raw), "png", 10, 10)

    # Exactly 100 search and 25 closed groups. Distinct reference pins prevent
    # accidental union of groups via shared captions.
    for i in range(100, 225):
        raw = _png(i, 10, 10)
        posts.append(Post(i, None, md5(raw)))
        candidates.append(Candidate(i, save(raw), label_sha256(["bow", f"item{i}"])))
    with ExitStack() as stack:
        f = _fixture(stack)
        vocabulary = (f.root / "wd" / "selected_tags.csv").read_bytes()
        vocab = hashlib.sha256(vocabulary).hexdigest()
        source = inventory_receipt(posts, prior, candidates, vocab)
        inventory = Inventory(tuple(posts), tuple(prior), tuple(candidates), vocab, digest(source))
        profile = f.profile
        weights = (f.root / "wd" / "model.safetensors").read_bytes()
        profile["tagger"].update(labels_sha256=vocab, weights_sha256=hashlib.sha256(weights).hexdigest())
        for detector in profile["detectors"]:
            model = f.settings["yolo_models"][detector["model_path"]]
            detector["model_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
        result = (hashes, inventory, source, save(f.data), vocabulary, profile,
                  observed_versions(f.settings), version_pin(f.settings, f.workspace, schema=V2))
    pipe.send((os.getpid(), result))


def serve(pipe, directory, spec, grant, environment, key=None):
    """A fresh authenticated server, queue, staging area and witness per role."""
    _check_server_process()
    # Independent backstop for a stuck startup, control pipe or queue shutdown.
    # This timer belongs only to the disposable server process.
    watchdog = threading.Timer(660, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        with pipe:
            _serve(pipe, directory, spec, grant, environment, key)
    finally:
        watchdog.cancel()


def _serve(pipe, directory, spec, grant, environment, key):
    import psutil
    import uvicorn
    from wdv3_server import journal, runtime
    from wdv3_server.app import create_app
    from wdv3_server.archive_stream import V2
    from wdv3_server.contract import require
    from wdv3_server.inference import inference_adapter
    from wdv3_server.prepare import prepare_adapter
    from wdv3_server.uploads import Uploads

    plan = spec.plan
    path = directory / "queue.sqlite"
    jid = journal.initialize(path, (plan,), grant)
    token = secrets.token_hex(32)
    probe = None
    captions = []
    with ExitStack() as stack:
        if plan.role == "evaluate":
            store = None
            execute, accept = spec.executor, spec.accept
        else:
            store = Uploads(directory / "inputs", spec, runtime.available)
            if plan.role == "prepare":
                require(environment.commitment == spec.challenge.environment_sha256)
                execute, accept = prepare_adapter(
                    spec, key=key, runtime=spec.challenge, available=runtime.available,
                    upload=store.open, directory=store.path)
            else:
                f = _fixture(stack)
                if plan.role == "search":
                    probe = lambda: environment
                execute, accept = inference_adapter(
                    spec, settings=f.settings, workspace=f.workspace, available=lambda: f.free,
                    upload=store.open, directory=directory / "archive", hooks=f.hooks,
                    event=captions.append, schema=V2)
        dispatch = Mock(wraps=execute)
        app = create_app(path=path, token=token, journal_id=jid, plans=(plan,),
                         grants=grant, executor=dispatch, acceptance=accept,
                         staging=store, environment_probe=probe)
        if store is not None:
            store.install(app)
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=0, log_config=None, access_log=False,
            proxy_headers=False, ws="none", loop="asyncio", lifespan="on"))
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            while not server.started:
                require(thread.is_alive())
                time.sleep(.01)
            try:
                pipe.send((os.getpid(), dict(pid=os.getpid(), created=psutil.Process().create_time(),
                                            port=sock.getsockname()[1], token=token,
                                            node=environment.node, journal_id=jid)))
                if not pipe.poll(630):
                    raise TimeoutError("Manager did not stop the synthetic server")
                command = pipe.recv()
            except (EOFError, BrokenPipeError, ConnectionResetError):
                # Manager vanished: close the listener without awaiting a job
                # or sending a success witness to a dead endpoint.
                return
            require(command == "stop")
            with app.state.journal.transaction() as db:
                job, = db.execute("SELECT id,plan,state,completed,total FROM jobs").fetchall()
                require(tuple(job)[1:] == (plan.sha256, "completed", len(plan.inputs), len(plan.inputs)))
        finally:
            server.should_exit = True
            thread.join(10)
            if thread.is_alive():
                os._exit(124)
        dispatch.assert_called_once()
        if plan.role in ("tag", "search"):
            require(f.hooks["wd"].called and f.hooks["yolo"].called)
        pipe.send((os.getpid(), (job[0], captions)))


def replay(pipe, bundle):
    _check_server_process()
    from audit.test_pod_archive_to_history import _phase_replay

    if _phase_replay(bundle):
        raise AssertionError((bundle / "replay-failure.json").read_text("utf-8"))
    pipe.send((os.getpid(), json.loads((bundle / "replay.json").read_bytes())))


class Wire:
    """Drop exactly one successful POST reply, after the remote commit."""
    def __init__(self, ready, lose_ack):
        from audit.pod_campaign_fixture import _transport

        self.transport = _transport(ready, ready)
        self.node = self.transport.node
        self.put = self.transport.put
        self._exchange = self.transport._exchange
        self.lose_ack = lose_ack
        self.submissions = []
        self.envelope = None

    def request(self, method, path, body=b"", key=""):
        reply = self.transport.request(method, path, body, key)
        if method == "POST" and path == "/v1/jobs":
            self.submissions.append((key, body, reply["job_id"]))
            if self.lose_ack:
                self.lose_ack = False
                raise ConnectionResetError("synthetic lost ACK")
        if path.endswith("/result"):
            self.envelope = reply
        return reply
