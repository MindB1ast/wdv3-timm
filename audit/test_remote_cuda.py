import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
import sys
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from audit import remote_cuda as cuda
from audit import remote_cuda_control as local
from audit.remote_cuda_groups import Guard, cuda_device
from audit.remote_cuda_models import Model, dictionary, scores, verify_detector, verify_forward
from audit.remote_package import WD, YOLO, build_package, canonical
from audit.test_remote_package import fixture, sha
from manager.optimizer_contract import ContractError
from Scripts.artifact_store import ArtifactStore
from Scripts.optimizer_executor import CandidateExecutor


def metadata(profile, path, device, digest_cache=None):
    files = {"weights": str(path / "model.safetensors"),
             "selected_tags.csv": str(path / "selected_tags.csv")}
    return (dict(model_id=WD, local_path=str(path), compute={"device": device}, files=files),
            dict(general={"bow"}, character=set(), ratings=set()))


class CudaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        job, _ = fixture(base, case=self)
        self.path = base / "bundle"
        self.digest = build_package(self.path, pilot=job)["plan_sha256"]
        self.enterContext(patch.object(cuda, "ROOT", self.path / "code"))
        self.enterContext(patch("Scripts.optimizer_executor._preflight_wd", metadata))
        self.job = job
        packages = dict(row.split("==") for row in
                        (self.path / "code/audit/remote_package_linux.lock").read_text().splitlines()
                        if row and not row.startswith("#"))
        environment = dict(python="3.11.17", cuda="12.6", gpu="fixture", packages=packages,
                           ram_mib=16000, vram_mib=12000, transformers=cuda.transformers_version())
        self.runtime = dict(cuda.runtime_identity(environment), platform="linux", arch="x86_64",
                            devices=1, device="cuda", synthetic=sum(i*(i ^ 3) for i in range(16)))
        self.enterContext(patch.object(cuda, "installation", return_value=environment))
        self.enterContext(patch.object(cuda, "worker_slot", return_value=nullcontext()))
        self.plan = cuda.bundle(self.path, self.digest)
        self.binding = dict(node="node-test", generation=3, session="test-session",
                            previous_journal_sha256="1"*64, expires=int(time.time()) + 600,
                            package_sha256=self.digest, transfer_sha256="2"*64,
                            runtime_sha256=sha(canonical(cuda.runtime_identity(environment))))
        self.args = (self.path, self.binding)
        self.store = ArtifactStore(self.path / "inputs", self.path / "results")
        self.executor = CandidateExecutor(
            self.store, device="cuda", wd_models={WD: str(self.path / "models/wd")},
            yolo_models={name: str(self.path / "models" / name) for name in YOLO.values()})

    def test_new_single_use_permit(self):
        preview = cuda.run(*self.args)
        self.assertEqual(len(preview["permit"]["initial_keys"]), 12)
        self.assertEqual(sha(canonical(preview["permit"])), preview["confirm_sha256"])
        with self.assertRaisesRegex(cuda.Blocked, "confirmation"):
            cuda.run(*self.args, "1" * 64)
        with self.assertRaisesRegex(cuda.Blocked, "confirmation"):
            cuda.run(self.path, dict(self.binding, node="node-other"), preview["confirm_sha256"])
        log = self.path / "cuda.jsonl"
        self.assertFalse(log.exists())
        with self.assertRaisesRegex(cuda.Blocked, "interrupted"):
            with cuda.consume(log, preview["permit"], preview["confirm_sha256"]):
                raise cuda.Blocked("interrupted")
        self.assertEqual([json.loads(line)["event"] for line in log.read_bytes().splitlines()],
                         ["consumed", "stopped"])
        with self.assertRaises(FileExistsError):
            cuda.run(*self.args, preview["confirm_sha256"])

    def test_optional_transformers_changes_actual_keys(self):
        from Scripts import inference_plan
        original = inference_plan.package_version
        keys = []
        for version in (None, "4.52.0"):
            def lookup(name):
                if name != "transformers":
                    return original(name)
                if version is None:
                    raise cuda.importlib.metadata.PackageNotFoundError(name)
                return version

            with patch.object(inference_plan, "package_version", lookup), \
                    patch.object(cuda.importlib.metadata, "version", lookup):
                environment = dict(cuda.installation.return_value, transformers=cuda.transformers_version())
                self.assertEqual(environment["transformers"], version)
                permit = cuda.authorization(self.executor, self.plan, self.binding, environment)
                keys.append(set(permit["initial_keys"]))
        self.assertTrue(keys[0].isdisjoint(keys[1]))

    def test_incompatible_keys_and_cpu(self):
        plan = self.executor.plan_series(self.plan["profiles"], self.plan["frames"])
        action = plan["actions"][0]
        cuda.check_action(action)
        with self.assertRaisesRegex(cuda.Blocked, "transformers_key_mismatch"):
            cuda.check_action(action, {"transformers": "0.invalid"})
        for key in ("computation_key", "model_key"):
            with self.assertRaisesRegex(cuda.Blocked, "incompatible"):
                cuda.check_action(dict(action, **{key: "0" * 64}))
        with self.assertRaisesRegex(cuda.Blocked, "cpu"):
            cuda.check_action(dict(action, model=dict(action["model"], compute={"device": "cpu"})))
        with self.assertRaisesRegex(cuda.Blocked, "cpu"):
            cuda_device("cpu")
        gpu, cpu = SimpleNamespace(device="cuda:0"), SimpleNamespace(device="cpu")
        network = SimpleNamespace(parameters=lambda: iter([gpu]))
        with self.assertRaisesRegex(cuda.Blocked, "cpu"):
            verify_forward(network, [gpu], cpu)
        with self.assertRaisesRegex(cuda.Blocked, "cpu"):
            verify_detector(SimpleNamespace(predictor=gpu, model=network),
                            [SimpleNamespace(boxes=SimpleNamespace(data=cpu))])
        with self.assertRaisesRegex(ContractError, "staged_cpu"):
            CandidateExecutor(self.store, wd_models={}, device="cuda", schedule="staged_cpu")

    def test_changed_package(self):
        (self.path / "models/wd/config.json").write_bytes(b"changed")
        with self.assertRaisesRegex(cuda.Blocked, "file_changed"):
            cuda.run(*self.args)

    def test_controller_rechecks_receipt_and_claims_before_execution(self):
        # Local delivery and remote store are distinct directories in production.
        local_dir = self.path.parent / "local"
        pin = build_package(local_dir, pilot=self.job)["plan_sha256"]
        target = dict(instance_id="node-test", generation=3, session="test-session",
                      deadline=self.binding["expires"] + 30)
        receipt = dict(**target, plan_sha256=pin, root="wdv3-" + pin, runtime=self.runtime,
                       host="fixture", port=22, user="worker", fingerprint="test-pin", phase="pilot")
        approval = local.digest(receipt)
        receipt_file = self.path.parent / "receipt.json"
        receipt_file.write_bytes(canonical(dict(receipt, sent=[], approval_sha256=approval)))
        previous = self.path.parent / "previous.jsonl"
        previous.write_bytes(b"".join(canonical(dict(event=e, plan_digest="a"*64)) + b"\n"
                                      for e in ["warmup_started", "warmup_interrupted"]))
        rental = Mock(path=self.path.parent / "rental.sqlite")
        rental.destination.return_value = target
        conn = Mock()
        conn.get_server_host_key.return_value.get_fingerprint.return_value = "test-pin"
        conn.run = AsyncMock(return_value=SimpleNamespace(stdout='{"complete":true}'))
        kwargs = dict(rental=rental, directory=local_dir, job=self.job, receipt_file=receipt_file,
                      approval=approval, previous_journal=previous, previous_plan="a"*64,
                      expires=self.binding["expires"])
        def invoke(**changes):
            return asyncio.run(local.control(conn, **dict(kwargs, **changes)))

        async def query(_, cmd, payload):
            if cmd == local.PROBE:
                return self.runtime
            self.assertEqual(set(payload), {"binding", "confirmation"})
            return cuda.run(self.path, payload["binding"])

        self.enterContext(patch.object(local, "query", query))
        with self.assertRaisesRegex(ValueError, "receipt"):
            invoke(approval="0"*64)
        with self.assertRaisesRegex(ValueError, "journal"):
            invoke(previous_plan="b"*64)
        rental.destination.return_value = dict(target, generation=4)
        with self.assertRaisesRegex(ValueError, "rental"):
            invoke()
        rental.destination.return_value = target
        confirmation = invoke()["confirm_sha256"]
        saved = previous.read_bytes()
        previous.write_bytes(saved + b"\n")
        with self.assertRaisesRegex(ValueError, "approval"):
            invoke(confirmation=confirmation)
        previous.write_bytes(saved)
        with patch.object(local, "query", AsyncMock(return_value=dict(self.runtime, gpu="other"))):
            with self.assertRaisesRegex(ValueError, "runtime"):
                invoke(confirmation=confirmation)
        conn.run.assert_not_awaited()
        conn.run.side_effect = ConnectionError("SSH lost")
        with self.assertRaisesRegex(ConnectionError, "SSH lost"):
            invoke(confirmation=confirmation)
        from audit import remote_import_cli
        claims = rental.path.parent / "cuda-claims"
        claim, = claims.iterdir()
        saved = claim.read_bytes()
        sftp = object()

        @asynccontextmanager
        async def reconnect(*args, **options):
            yield conn

        @asynccontextmanager
        async def channel():
            yield sftp

        conn.start_sftp_client = channel
        transport = SimpleNamespace(SSHClient=object, connect=reconnect, import_known_hosts=lambda _: ())
        progress = AsyncMock(ref="recovered")
        options = dict(kwargs, key=receipt_file, confirmation=confirmation)
        del options["rental"]
        with patch.dict(sys.modules, asyncssh=transport), patch.object(remote_import_cli, "Rental", return_value=rental):
            with self.assertRaisesRegex(ValueError, "unapproved"):
                asyncio.run(remote_import_cli.recover(progress, **dict(options, confirmation="f"*64)))
            result = asyncio.run(remote_import_cli.recover(progress, **options))
        self.assertTrue(result["read_only"])
        progress.assert_awaited_once_with(sftp, json.loads(saved)["permit"], confirmation)
        self.assertEqual(list(claims.iterdir()), [claim])
        self.assertEqual(claim.read_bytes(), saved)
        with self.assertRaises(FileExistsError):
            invoke(confirmation=confirmation)
        conn.run.assert_awaited_once()

    def simulate(self, *, fail_at=None, empty=False, limits=None, passes=None):
        if limits:
            self.plan["limits"].update(limits)
            raw = canonical(self.plan)
            (self.path / "plan.json").write_bytes(raw)
            self.binding["package_sha256"] = sha(raw)
        self.enterContext(patch("audit.remote_cuda_groups.memory_mib", return_value=(128, 64)))
        # Filtering consumes precomputed raw scores. Avoid importing torch via
        # the unused RegionTagger class in the ComfyUI evidence module.
        self.enterContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None)}))
        self.calls = []
        self.log = self.path / "cuda.jsonl"

        def inference(name):
            events = [json.loads(line) for line in self.log.read_bytes().splitlines()]
            self.assertTrue(any(event["event"] == "reserved" for event in events))
            self.calls.append(name)
            if len(self.calls) == fail_at:
                raise RuntimeError("CUDA out of memory")

        gpu = SimpleNamespace(device="cuda:0")

        class Network:
            def register_forward_pre_hook(self, callback):
                return patch.object(self, "before", callback, create=True)

            def register_forward_hook(self, callback):
                return patch.object(self, "after", callback, create=True)

            def parameters(self):
                return iter([gpu])

            def to(self, device):
                pass

            def forward(self, phase, name):
                for _ in range((passes or {}).get(phase, 1)):
                    self.before(self, [gpu])
                    inference(name)
                    if hasattr(self, "after"):
                        self.after(self, [gpu], gpu)

        class Detector(Network):
            def __init__(self, name):
                self.name = name
                self.predictor = SimpleNamespace(device="cuda:0", done_warmup=False)
                self.model = Network()

            def __call__(self, image, **kwargs):
                if not self.predictor.done_warmup:
                    self.model.forward("warmup", "warmup")
                    self.predictor.done_warmup = True
                self.model.forward("yolo", self.name)
                boxes = Boxes()
                if not empty and self.name == "person":
                    boxes.append(SimpleNamespace(conf=[.9], cls=[0],
                                                 xyxy=[SimpleNamespace(tolist=lambda: [0, 0, 2, 2])]))
                return [SimpleNamespace(boxes=boxes)]

        class Boxes(list):
            data = gpu

        def yolo(model):
            model.network = Detector("person" if model.path.name.startswith("person") else "face")

        def wd(model):
            model.network = Network()
            model.categories = dict(general=["bow"], character=[], ratings=[])

            def score(images):
                model.network.forward("wd", "wd")
                return [dict(general={"bow": 0.75}, character={}, ratings={}) for _ in images]

            model.tagger = SimpleNamespace(score_batch=score)

        self.enterContext(patch.object(Model, "_load_yolo", yolo))
        self.enterContext(patch.object(Model, "_load_wd", wd))
        self.confirm = cuda.run(*self.args)["confirm_sha256"]
        return cuda.run(*self.args, self.confirm)

    def test_expanded_crops(self):
        result = self.simulate()
        self.assertTrue(result["complete"])
        self.assertEqual(self.calls.count("person"), 4)
        self.assertEqual(self.calls.count("face"), 4)
        self.assertEqual(self.calls[10:], ["wd"] * 8)
        self.assertEqual(self.calls.count("warmup"), 2)
        log = [json.loads(line) for line in self.log.read_bytes().splitlines()]
        self.assertEqual(log[-1]["actual"], dict(yolo_load=2, yolo_warmup=2, yolo_inference=8,
                                                 wd_load=1, wd_inference=8))
        self.assertEqual([r for r in log if r["event"] == "reserved"][-1]["calls"], 21)
        from audit.remote_import import geometry, raw_scores
        for action in result["plan"]["actions"]:
            payload = self.store.load(action["artifact_id"])["payload"]
            if action["stage"] == "yolo_geometry":
                geometry(payload, (4, 3), action["dispatch"]["source_spec"], 512)
            else:
                self.assertEqual(raw_scores(payload, [("general", "bow")]), [0.75])
        self.assertEqual(sum(a["stage"] == "wd_crop" for a in result["plan"]["actions"]), 4)
        for frame in result["results"]["D"]["frames"].values():
            self.assertNotIn("person", frame["regions"])

    def test_empty_detection(self):
        result = self.simulate(empty=True)
        self.assertTrue(result["complete"])
        self.assertEqual(self.calls[10:], ["wd"] * 4)

    def test_crop_overrun_before_wd_load(self):
        with self.assertRaisesRegex(cuda.Blocked, "crop_limit"):
            self.simulate(limits={"max_crops": 3})
        self.assertEqual(len(self.calls), 10)
        self.assertNotIn("wd", self.calls)

    def test_oom_preserves_stages_and_blocks_replay(self):
        with self.assertRaisesRegex(cuda.Blocked, "oom"):
            self.simulate(fail_at=4)
        self.assertEqual(len(self.calls), 4)
        events = [json.loads(line) for line in self.log.read_bytes().splitlines()]
        published = [e for e in events if e["event"] == "published"]
        self.assertEqual(len(published), 2)
        self.assertEqual(events[-1]["actual"], dict(yolo_load=1, yolo_warmup=1, yolo_inference=3))
        for event in published:
            self.assertEqual(self.store.lookup(event["key"])["artifact_id"], event["artifact_id"])
        with self.assertRaisesRegex(cuda.Blocked, "unclean_store"):
            cuda.run(*self.args, self.confirm)
        self.assertEqual(len(self.calls), 4)

    def test_limits_before_first_call(self):
        with self.assertRaisesRegex(cuda.Blocked, "call_limit"):
            self.simulate(limits={"max_model_calls": 5})
        self.assertEqual(self.calls, [])

    def test_missing_yolo_warmup(self):
        with self.assertRaisesRegex(cuda.Blocked, "unexpected_pass"):
            self.simulate(passes={"warmup": 0})
        self.assertEqual(self.calls, [])

    def test_extra_yolo_pass(self):
        with self.assertRaisesRegex(cuda.Blocked, "unexpected_pass"):
            self.simulate(passes={"yolo": 2})
        self.assertEqual(len(self.calls), 2)

    def test_missing_wd_pass(self):
        with self.assertRaisesRegex(cuda.Blocked, "missing_pass"):
            self.simulate(passes={"wd": 0})
        self.assertNotIn("wd", self.calls)

    def test_extra_wd_pass(self):
        with self.assertRaisesRegex(cuda.Blocked, "unexpected_pass"):
            self.simulate(passes={"wd": 2})
        self.assertEqual(self.calls.count("wd"), 1)

    def test_memory_and_time(self):
        guard = Guard(dict(limits=self.plan["limits"], expires=time.time() + 10), None, self.store)
        for memory, reason in (((20000, 0), "ram_limit"), ((0, 12000), "vram_limit")):
            with patch("audit.remote_cuda_groups.memory_mib", return_value=memory):
                with self.assertRaisesRegex(cuda.Blocked, reason):
                    guard.check()
        guard.compute = guard.limits["max_compute_seconds"]
        with self.assertRaisesRegex(cuda.Blocked, "compute_limit"):
            guard.check()
        guard.started -= guard.limits["max_wall_seconds"]
        with self.assertRaisesRegex(cuda.Blocked, "deadline"):
            guard.check()

    def test_dictionary_order_and_invalid_scores(self):
        path = self.path / "models/wd/selected_tags.csv"
        path.write_text("name,category\nbow,0\nbag,0\n")
        labels = SimpleNamespace(names=["bag", "bow"], general=[0, 1], character=[], rating=[])
        with self.assertRaisesRegex(cuda.Blocked, "dictionary_order"):
            dictionary(path, labels)
        labels.names.reverse()
        categories = dictionary(path, labels)
        for invalid in (float("nan"), float("inf"), -0.01, 1.01):
            with self.assertRaisesRegex(cuda.Blocked, "score_range"):
                scores(dict(general={"bow": 0.5, "bag": invalid}, character={}, ratings={}), categories)
