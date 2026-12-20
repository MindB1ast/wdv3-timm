"""Private CLI → Manager acceptance. No socket, provider, live DB or subprocess."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from manager.api import create_app
from manager.catalog import Catalog, revision
from manager.locking import locked
from . import comfy_pod, remote_comfy
from .comfy_lease import ComfyLease
from .comfy_queue import read, save
from .remote_rental import Blocked, GPU
from .test_comfy_pair import config, report
from .test_remote_comfy_manager import Fixture
from .test_remote_rental import Fake


class Wire:
    """Run the actual pod dispatcher against a fake ComfyUI HTTP boundary."""
    def __init__(self, case, root, pair, policy):
        self.root = root
        (root/"output").mkdir()
        self.stdin = self.stdout = self
        self.sent, self.replies = Queue(), Queue()
        self.prompts, self.interrupts = {}, []
        self.fail_second = False
        self.execution_error = False
        self.lost_ack = False
        self.pending = False
        self.posts = []
        stats = report(pair, policy)
        stats["system"] = {"comfyui_version": "0.49.0"}
        self.nodes = stats["nodes"]
        case.enterContext(patch.object(comfy_pod, "sys", SimpleNamespace(stdin=iter(self.sent.get, None))))
        case.enterContext(patch.object(comfy_pod, "reply", self.replies.put))
        case.enterContext(patch.object(comfy_pod, "prepare", return_value=(stats["used"], stats["files"])))
        case.enterContext(patch.object(comfy_pod, "server", return_value=nullcontext((stats, stats["sockets"]))))
        case.enterContext(patch.object(comfy_pod, "http", self.http))
        self.thread = Thread(target=self.dispatch, daemon=True)
        self.thread.start()
        case.addCleanup(self.thread.join, 2)
        case.addCleanup(self.sent.put, None)

    def dispatch(self):
        try:
            line = self.sent.get()
            if line:
                request = comfy_pod.serve(self.root, json.loads(line))
                self.replies.put({"request": request, "payload": {"clean": True}})
        except Exception as exc:
            self.replies.put(exc)

    def http(self, route, body=None):
        if route == "/object_info":
            return self.nodes
        if route == "/prompt":
            uid = body["prompt_id"]
            self.posts.append(uid)
            self.prompts[uid] = body["prompt"]
            if self.lost_ack:
                raise TimeoutError("lost ACK")
            return {"prompt_id": uid, "node_errors": {}}
        if route.startswith("/history/"):
            if self.pending:
                return {}
            uid = route.split("/")[-1]
            if self.execution_error and len(self.posts) == 2:
                return {uid: dict(status=dict(completed=False, status_str="error"))}
            graph = self.prompts[uid]
            size = graph["74"]["inputs"]
            name = f"Anima_{len(self.prompts):05d}_.png"
            color = graph["77"]["inputs"]["text"].split(", ")[-1]
            Image.new("RGB", (size["width"], size["height"]), color).save(self.root/"output"/name)
            if self.fail_second and len(self.prompts) == 2:
                graph["76"]["inputs"]["seed"] += 1
            image = dict(type="output", subfolder="", filename=name)
            return {uid: dict(prompt=[1, uid, graph, {}, ["46"]],
                              status=dict(completed=True, status_str="success"),
                              outputs={"46": dict(images=[image])})}
        if route == "/queue" and body is None:
            self.pending = False
            uid = self.posts[-1]
            return dict(queue_pending=[[1, uid, self.prompts[uid]]], queue_running=[])
        if route in ("/queue", "/interrupt"):
            self.interrupts.append(body)
            return {}
        raise AssertionError(route)

    def write(self, data):
        self.sent.put(data)

    async def drain(self):
        pass

    async def read(self, size):
        value = self.replies.get(timeout=3)
        if isinstance(value, Exception):
            raise value
        return json.dumps(value).encode()+b"\n"


class Acceptance(Fixture):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.root = root
        frames = root/"frames"
        frames.mkdir()
        Image.new("RGB", (96, 64), "green").save(frames/"original.png")
        self.cat = Catalog(root/"manager")
        self.cat.scan(self.cat.register(frames, True))
        app = create_app(self.cat.data, root/"models")
        self.horde = app.state.horde
        self.enterContext(patch.object(self.horde, "call", side_effect=AssertionError("network")))
        origin = "http://127.0.0.1:8765"
        self.client = TestClient(app, base_url=origin, headers={"origin": origin})
        self.addCleanup(self.client.close)
        self.post("methods", dict(stage="tag_description_review", name="fixture",
                                  procedure="inspect", reason="fixture"))
        self.post("methods/1/accept?expected=0", {})
        data = config()
        data.update(directs=[], size=[96, 64])
        for color in ("red", "blue"):
            with self.cat.open(True) as db:
                version = revision(db, 1, {"tags": ["sky", color]}, "fixture", parent=1, activate=False)
            run = self.begin()
            obs = self.post("review/input", dict(run=run, image=1, version=version, scene="sky"))
            direct = self.post("review/report", dict(run=run, task="direct", model="fixture",
                               observation=obs["observation"], summary="scene", coverage=["scene"], findings=[]))
            data["directs"].append(self.report(direct["attempt"]))
        save(root/"pair.json", data)
        target = dict(host="host", user="root", port=22, encrypted_key=False,
                      fingerprint="SHA256:"+"x"*43)
        save(root/"target.json", target)
        self.fake = Fake()
        gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.lease = ComfyLease(gpu, root/"comfy-only")
        self.enterContext(patch("manager.comfy_evidence.ROOT", self.lease.root))
        self.enterContext(patch("audit.comfy_queue.unlock"))
        self.enterContext(locked(self.lease.path.with_suffix(".nonce.lock")))
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.lease._watch_cycle("nonce")
        self.enterContext(patch.object(remote_comfy, "GPU", return_value=gpu))
        self.enterContext(patch.object(remote_comfy, "ComfyLease", return_value=self.lease))
        self.enterContext(patch("builtins.input", side_effect=lambda text: text.strip().split(": ")[-1]))
        self.wire = Wire(self, root, *remote_comfy.inputs(data))
        ssh = MagicMock()
        self.enterContext(patch.dict("sys.modules", asyncssh=SimpleNamespace(
            connect=ssh, SSHClient=object, import_known_hosts=lambda _: ())))
        conn = MagicMock()
        ssh.return_value.__aenter__.return_value = conn
        conn.get_server_host_key.return_value.get_fingerprint.return_value = target["fingerprint"]
        conn.create_process.return_value.__aenter__.return_value = self.wire
        self.cli("create", root/"pair.json")
        self.fake.nodes[0]["cost_so_far_kop"] = 7
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            self.lease._watch_cycle("nonce")

    def cli(self, *args):
        with redirect_stdout(StringIO()):
            remote_comfy.main([*map(str, args), "--manager", str(self.cat.data)])

    def operate(self):
        output = self.cat.data/"comfyui"
        try:
            self.cli("run", self.root/"pair.json", self.root/"target.json", "unused", output)
        finally:
            if output.exists():
                self.folder, = output.iterdir()
                self.pair = self.folder.name
                self.jobs = read(self.folder/"manifest.json")["jobs"]

    def test_operator_to_comparative_and_legacy(self):
        self.operate()
        self.assertEqual(self.fake.calls, ["create", "stop"])
        state = read(self.folder/"state.json")
        self.assertTrue(state["clean"] and state["received"] > 0 and state["sent"] > 0)
        self.assertEqual(state["jobs"], self.jobs)
        with self.lease.locked() as record:
            self.assertEqual(record["reason"], "complete")
            self.assertEqual(record["quote"]["transfer_kop"], 39)
            self.assertEqual(record["claimed"], state["session"])
        stop = read(self.folder/"stop.json")
        self.assertEqual((stop["status"], stop["cost_kop"], stop["disk_kop_h"]), ("stopped", 7, 10))
        self.assertEqual([j["prompt_id"] for j in self.jobs], list(self.wire.prompts))
        events = self.generations()
        pair = self.pair_reports(events, features=[dict(feature="color", before=[1], after=[1])])
        self.assertEqual(pair["comparison"]["settings"], self.jobs[0]["settings"])
        self.assertEqual(self.report(pair["attempt"])["kind"], "comparative")
        old, legacy = self.start(self.horde_job())
        self.assertEqual(legacy["job"]["provider"], "horde")
        other = self.finish(old, legacy)["attempt"]
        self.pair_reports([events[0], other], 409)
        (self.folder/"A.png").write_bytes((self.folder/"B.png").read_bytes())
        self.start(self.jobs[0]["id"], 409, provider="comfyui")

    def test_unknown_post_queue_then_history_without_replay(self):
        self.wire.lost_ack = self.wire.pending = True
        self.operate()
        self.assertTrue(self.register()["complete"])
        self.assertEqual(self.wire.posts, [job["prompt_id"] for job in self.jobs])
        self.assertFalse(self.wire.pending)

    def test_before_first_import_requires_independent_receipt(self):
        self.operate()
        proof = self.lease.root/"receipts"/(self.pair+".json")
        proof.rename(self.folder/"receipt.json")
        self.register(409)
        (self.folder/"receipt.json").rename(proof)
        for name in ("plan.json", "policy.json", "environment.json", "stop.json",
                     "A.graph.json", "B.history.json"):
            path = self.folder/name
            raw = path.read_bytes()
            path.write_bytes(b"{}")
            self.register(409)
            path.write_bytes(raw)
        manifest = read(self.folder/"manifest.json")
        for job in manifest["jobs"]:
            job["settings"]["seed"] += 1
        save(self.folder/"manifest.json", manifest)
        self.register(409)
        import hashlib
        for job in manifest["jobs"]:
            job["settings"]["seed"] -= 1
        png = self.folder/"A.png"
        with Image.open(png) as original:
            changed = Image.new("RGB", original.size, "yellow")
        changed.save(png)
        manifest["jobs"][0]["sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
        save(self.folder/"manifest.json", manifest)
        self.register(409)

    def test_direct_and_size_rechecked_before_payment_and_submission(self):
        data = read(self.root/"pair.json")
        for field, value in (("event", "direct-fake"), ("reviewed_tags", ["wrong"]), ("version", 99)):
            with patch.dict(data["directs"][1], {field: value}):
                save(self.root/"bad.json", data)
                with self.assertRaises(ValueError):
                    self.cli("create", self.root/"bad.json")
        save(self.root/"bad.json", dict(data, size=[192, 128]))
        with self.assertRaises(ValueError):
            self.cli("create", self.root/"bad.json")
        with patch("audit.comfy_queue.local_export", return_value={"changed": True}), \
                self.assertRaisesRegex(Blocked, "Direct"):
            self.cli("run", self.root/"pair.json", self.root/"target.json", "unused", self.cat.data/"comfyui")
        self.assertFalse(self.wire.prompts)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def after_a(self, change):
        def intercept(path, value):
            result = save(path, value)
            if path.name == "state.json" and value.get("phase") == "verified" and value["side"] == "A":
                with self.lease.locked() as state:
                    change(state)
            return result
        return patch("audit.comfy_queue.save", intercept)

    def replace_monitor_after_a(self, **replacement):
        def replace(state):
            state["watch"].update(replacement)
            self.assertTrue(self.lease._live(state["watch"], state["account"]))

        with self.after_a(replace), self.assertRaisesRegex(Blocked, "independent monitor"):
            self.operate()
        self.assertEqual(len(self.wire.posts), 1)
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_replaced_pid_blocks_second_post(self):
        self.replace_monitor_after_a(pid=999998)

    def test_replaced_nonce_blocks_second_post(self):
        with locked(self.lease.path.with_suffix(".other.lock")):
            self.replace_monitor_after_a(nonce="other")

    def test_same_monitor_recovers_off_loop_before_b(self):
        loop_thread = get_ident()
        def withdraw(state):
            beat = state.pop("watch")
            state["watch_recovery"] = dict(
                previous_watch=beat, binding=list(self.lease._binding(state)), at=self.lease.clock(),
                last_ok=beat["at"], last_mono=self.lease.monotonic(), last_cost=state["cost_kop"],
                code="timeout", phase="reconcile", failures=1, outcome="retry")

        def recover(seconds):
            self.assertNotEqual(get_ident(), loop_thread)
            self.assertEqual(len(self.wire.posts), 1)
            with self.lease.locked() as state:
                recovery = state["watch_recovery"]
                recovery.update(outcome="recovered", ended=self.lease.clock())
                state["watch"] = dict(recovery["previous_watch"], at=recovery["ended"])

        with self.after_a(withdraw), patch("audit.remote_rental.time.sleep", side_effect=recover) as wait:
            self.operate()
        wait.assert_called_once()
        self.assertEqual(len(self.wire.posts), 2)

    def test_wrong_seed_partial_no_retry(self):
        self.wire.fail_second = True
        with self.assertRaisesRegex(Blocked, "graph"):
            self.operate()
        self.assertEqual(self.fake.calls, ["create", "stop"])
        registered = self.register()
        self.assertFalse(registered["complete"])
        self.assertIn("graph", registered["reason"])
        self.assertEqual(len(self.jobs), 1)
        self.finish(*self.start(self.jobs[0]["id"], provider="comfyui"))
        self.start(self.pair+"-B", 409, provider="comfyui")
        self.assertEqual(self.wire.interrupts[-1], {"prompt_id": list(self.wire.prompts)[1]})
        with self.assertRaises(Blocked):
            self.cli("run", self.root/"pair.json", self.root/"target.json", "unused", self.cat.data/"comfyui")
        self.assertEqual(len(self.wire.prompts), 2)

    def test_execution_failure_survives_partial_import(self):
        self.wire.execution_error = True
        with self.assertRaisesRegex(Blocked, "execution failed"):
            self.operate()
        reason = self.register()["reason"]
        self.assertIn("B:", reason)
        self.assertIn("execution failed", reason)
        _, data = self.start(self.jobs[0]["id"], provider="comfyui")
        self.assertEqual(data["job"]["partial_reason"], reason)
        self.assertEqual(len(self.wire.posts), 2)


class Pilot(unittest.TestCase):
    def test_isolated_cuda_pilot(self):
        from .test_remote_cuda import CudaTest
        pilot = CudaTest("test_expanded_crops")
        self.addCleanup(pilot.doCleanups)
        with patch("audit.remote_comfy.run", side_effect=AssertionError("Comfy in pilot")), \
             patch("audit.comfy_queue.execute", side_effect=AssertionError("Comfy in pilot")):
            pilot.setUp()
            pilot.test_expanded_crops()
            self.assertTrue((pilot.path/"code/audit/remote_cuda.py").is_file())
            self.assertFalse(list((pilot.path/"code/audit").glob("*comfy*")))
