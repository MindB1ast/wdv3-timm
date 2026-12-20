"""Opt in with WDV3_LOCAL_PYTHON=/absolute/path/to/full/python.

Run python -B -m unittest -v audit.test_pod_local_smoke on Windows or Linux.
WDV3_LOCAL_INFERENCE=1 additionally runs one real CPU Full ViT job.
"""
import hashlib
import os
import secrets
import sys
import time
import unittest
from contextlib import closing, contextmanager
from dataclasses import asdict
from functools import cached_property
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import psutil

from manager.optimizer_contract import validate_profile
from manager.pod_client import canonical
from manager.pod_local import LocalServer
from manager.pod_loopback import _validate
from manager.pod_transport import CHUNK, HTTPProtocol
from wdv3_server import runtime
from wdv3_server.archive_stream import V2
from wdv3_server.contract import PROTOCOL, Plan, digest, is_hex
from wdv3_server.manifest import LIMITS, MIB, RESERVE, Memory, Original, schedule


MODELS = Path(__file__).resolve().parents[1] / "models"
WD = MODELS / "taggers" / "wd-vit-tagger-v3"
YOLO = MODELS / "yolo"
STARTUP_WORKSPACE = Memory(128 * MIB, 0)
PYTHON = os.environ.get("WDV3_LOCAL_PYTHON")


def _failure_diagnosis(transport, path, job, plan_sha256):
    try:
        reply = transport.request("GET", path + "/diagnostic")
    except Exception:
        # Preserve the original failed state without printing transport details.
        return "diagnosis unavailable"
    for code in ("memory", "low_ram"):
        if reply == dict(job_id=job, plan_sha256=plan_sha256, code=code):
            return f"code={code}"
    return "diagnosis unavailable"


class FailureDiagnosisTest(unittest.TestCase):
    def test_single_bodyless_get_with_loopback_headers(self):
        job, plan = "a" * 32, "b" * 64
        path = "/v1/jobs/" + job
        transport = HTTPProtocol()
        transport._exchange = Mock(return_value=dict(job_id=job, plan_sha256=plan, code="low_ram"))

        self.assertEqual(_failure_diagnosis(transport, path, job, plan), "code=low_ram")
        transport._exchange.assert_called_once()
        method, route, headers, blocks, size, _ = transport._exchange.call_args.args
        self.assertEqual((method, route, b"".join(blocks), size), ("GET", path + "/diagnostic", b"", 0))
        _validate(method, route, headers, size)


@unittest.skipUnless(PYTHON, "set WDV3_LOCAL_PYTHON to the full Python executable")
class LocalSmokeTest(unittest.TestCase):
    observer = None

    @cached_property
    def full_workspace(self):
        # Share one validated budget between the optional monitor and version_pin.
        from Scripts.low_ram_loaders import validate_fp32_safetensors
        from wdv3_server.inference import cpu_vit_workspace

        return cpu_vit_workspace(validate_fp32_safetensors(WD / "model.safetensors"))

    def setUp(self):
        from PIL import Image, ImageDraw

        python = Path(PYTHON)  # Keep the venv launcher/symlink.
        self.assertTrue(python.is_absolute() and python.is_file(),
                        "WDV3_LOCAL_PYTHON must be an absolute path to a Python executable")
        self.assertTrue(YOLO.is_dir(), f"Missing local model directory: {YOLO}")
        for name in ("config.json", "model.safetensors", "selected_tags.csv"):
            path = WD / name
            self.assertTrue(path.is_file() and path.stat().st_size, f"Missing or empty: {path}")
        self.vocabulary = hashlib.sha256((WD / "selected_tags.csv").read_bytes()).hexdigest()
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = self.root / "sample.png"
        with Image.new("RGB", (128, 96), "white") as image:
            ImageDraw.Draw(image).ellipse((24, 8, 103, 87), fill="red")
            image.save(source)
            self.data = source.read_bytes()
            self.entry = Original(secrets.token_hex(16), hashlib.sha256(self.data).hexdigest(),
                                  len(self.data), "png", *image.size)
        self.session = secrets.token_hex(16)
        self.profile = validate_profile(dict(
            schema_version=1, name="local-smoke", tagger=dict(model="vit"),
            detectors=[], full=dict(gen_threshold=0.35, char_threshold=0.85)))
        self.server = LocalServer(python, timeout=180)

    def memory_info(self, workspace):
        return (f"available RAM: {runtime.available().ram // MIB} MiB; "
                f"CPU workspace: {workspace.ram // MIB} MiB + reserve: {RESERVE // MIB} MiB")

    def check_memory(self, workspace, stage):
        try:
            runtime.available().admit(workspace)
        except MemoryError:
            self.fail(f"Insufficient memory {stage} startup; " + self.memory_info(workspace))

    @contextmanager
    def running(self, generation, workspace):
        config = dict(session_id=self.session, generation=generation, device="cpu",
                      directory=str(self.root / f"session-{generation}"),
                      wd_models=str(WD), yolo_models=str(YOLO), workspace=asdict(workspace),
                      entries=[asdict(self.entry)], profile=self.profile)
        runtime.check_space(self.root, self.entry.size)
        self.check_memory(workspace, "before")
        with self.server:
            try:
                ready = self.server.start(config)
            except (RuntimeError, TimeoutError) as exc:
                self.fail(f"Local startup refused: {exc}; {self.memory_info(workspace)}. "
                          "Check full Python dependencies, model files and socket ownership.")
            self.check_memory(workspace, "after")
            transport = self.server.transport
            self.server.verify()
            launch = self.server._launch
            proc = launch.proc
            chain = launch.chain
            self.assertEqual(chain[0].pid, proc.pid)
            self.assertEqual(chain[-1].pid, ready["pid"])
            owner = chain[-1].live()
            if sys.platform == "linux":
                self.assertEqual(len(chain), 2)
                self.assertEqual(owner.ppid(), proc.pid)
            for process in (chain[0].live(), owner):
                self.assertFalse(any(transport.token in arg for arg in process.cmdline()))
            self.assertEqual(ready["device"], "cpu")
            self.assertEqual(transport.request("GET", "/v1/health"), dict(
                protocol=PROTOCOL, session_id=self.session, generation=generation,
                journal_id=ready["journal_id"], ready=True))
            if self.observer is not None:
                self.observer.ready(generation, owner.pid, owner.create_time())
            # The child's V2 version_pin binds this launch's workspace and engine versions.
            plan = Plan(PROTOCOL, self.session, generation, "tag", "ordinary", None,
                        (self.entry.commitment,), schedule((self.entry,)), digest([self.profile]),
                        LIMITS, ready["versions_sha256"], self.vocabulary)
            self.assertEqual(ready["plan_sha256"], plan.sha256)
            yield transport, plan, ready["journal_id"]
        self.assertEqual(proc.returncode, 0)
        self.assertFalse(owner.is_running())
        self.assertIsNone(self.server.transport)
        with self.assertRaises(RuntimeError):
            transport.verify()

    def assert_unauthorized(self, token=None):
        # The production transport always supplies the current Bearer header.
        self.server.verify()
        with closing(HTTPConnection("127.0.0.1", self.server.transport.port, timeout=10)) as conn:
            conn.auto_open = False
            conn.connect()
            self.server.verify(conn.sock)
            headers = {} if token is None else {"Authorization": "Bearer " + token}
            conn.request("GET", "/v1/health", headers=headers)
            with conn.getresponse() as response:
                self.assertEqual(response.status, 401)

    def test_start_restart_and_close(self):
        with self.running(1, STARTUP_WORKSPACE) as (old, first, journal):
            self.assert_unauthorized()
        with self.running(2, STARTUP_WORKSPACE) as (current, second, new_journal):
            self.assertNotEqual(journal, new_journal)
            self.assertEqual(first.versions_sha256, second.versions_sha256)
            self.assertFalse(secrets.compare_digest(old.token, current.token))
            self.assert_unauthorized()
            self.assert_unauthorized(old.token)
            self.assertTrue(current.request("GET", "/v1/health")["ready"])

    @unittest.skipUnless(os.environ.get("WDV3_LOCAL_INFERENCE") == "1",
                         "set WDV3_LOCAL_INFERENCE=1 for one real inference")
    def test_full_vit(self):
        workspace = self.full_workspace
        with self.running(1, workspace) as (transport, plan, journal):
            self.assertLessEqual(len(self.data), CHUNK)
            transport.put(self.entry.ref, plan.sha256, self.entry.size, (self.data,),
                          time.monotonic() + 60)
            ack = transport.request("POST", "/v1/jobs", canonical(plan.request(journal)),
                                    secrets.token_hex(16))
            job = ack["job_id"]
            self.assertTrue(is_hex(job))
            self.assertEqual(ack, dict(job_id=job, state="queued", completed=0, total=1))
            path = "/v1/jobs/" + job
            deadline = time.monotonic() + 300
            while True:
                status = transport.request("GET", path)
                self.assertEqual(status["job_id"], job)
                self.assertEqual(status["total"], 1)
                state = status["state"]
                if state == "completed":
                    self.assertEqual(status["completed"], 1)
                    break
                if state not in ("queued", "running"):
                    diagnosis = "diagnosis unavailable"
                    if state == "failed":
                        diagnosis = _failure_diagnosis(transport, path, job, plan.sha256)
                    self.fail(f"Full ViT state={state}; {diagnosis}. "
                              f"Check model dependencies and resource limits; "
                              + self.memory_info(workspace))
                if state == "running" and self.observer is not None:
                    self.observer.inference(plan.generation)
                if time.monotonic() >= deadline:
                    transport.request("POST", path + "/cancel")
                    self.fail(f"Full ViT timed out in {state}; cancellation requested; "
                              + self.memory_info(workspace))
                time.sleep(0.5)

            result = transport.request("GET", path + "/result")
            link = result["result"]
            self.assertEqual(result, dict(job_id=job, plan_sha256=plan.sha256, result=link))
            self.assertEqual(link, dict(archive=plan.sha256, schema=V2,
                                        size=link["size"], sha256=link["sha256"]))
            self.assertTrue(is_hex(link["sha256"], 64))
            self.assertIs(type(link["size"]), int)
            self.assertGreater(link["size"], 0)
            archive = self.root / f"session-{plan.generation}" / f"{plan.sha256}.jsonl"
            self.assertEqual(archive.stat().st_size, link["size"])
            with archive.open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), link["sha256"])
            event = transport._exchange("GET", path + "/first-caption", "", (), 0, 10)
            self.assertEqual(event, dict(event="caption", job_id=job, journal_id=journal,
                                         ref=self.entry.ref, plan_sha256=plan.sha256,
                                         caption=event["caption"]))
            self.assertIsInstance(event["caption"], str)
            self.assertTrue(event["caption"].strip(), "Empty Full ViT caption")
