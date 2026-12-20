import asyncio
import base64
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from PIL import Image

from manager.locking import locked
from . import comfy_pod
from .comfy_lease import Blocked, ComfyLease, limits, quote
from .comfy_pair import BRANCH, approve, fingerprint, graph, settings
from .comfy_queue import connect, execute, read, ready, seal, OUTPUTS, Tunnel
from .comfy_wheels import build
from .remote_comfy import inputs, main
from .remote_rental import GPU, digest
from .test_remote_rental import Fake, P, offer


def config():
    return dict(
        directs=[dict(kind="direct", outcome="success", image=42, version=i, event=f"direct-{i}",
                      reviewed_tags=["cloud", color], evidence=["secret.png"])
                 for i, color in enumerate(("blue", "orange"), 1)],
        size=[1800, 1200], seed=34172, cached=[],
        wheels="linux-cp312-cu128",
        rental=dict(asdict(P), disk_bytes=40*10**9, upload_bytes=12*10**9, download_bytes=10**8,
                    prepare_s=300, work_s=300, export_s=60, stop_s=120, budget_kop=1000,
                    max_running_kop_h=700, max_stopped_kop_h=30, expected_traffic_kop_gb=3))


def report(pair, policy):
    nodes = {}
    for key, node in graph(pair, "").items():
        required = {}
        for field, value in node["inputs"].items():
            kind = (OUTPUTS[value[0]] if isinstance(value, list) else
                    "INT" if type(value) is int else "FLOAT" if type(value) is float else
                    "STRING" if field in ("text", "filename_prefix") else [value])
            required[field] = [kind]
        nodes[node["class_type"]] = dict(input=dict(required=required), output_node=key=="46",
                                          output=[OUTPUTS[key]] if key in OUTPUTS else [])
    return dict(devices=[dict(type="cuda", vram_free=11*1024**3)], free=2*10**9,
                sockets=["0100007F:1FFC"], nodes=nodes,
                isolation=dict(uid=65534, gid=65534, capabilities=0, no_new_privs=True,
                               interfaces=["lo"], same_netns=True),
                files={i["name"]: i["sha256"] for i in policy["files"]}, used=policy["inbound_bytes"])


class Planning(unittest.TestCase):
    def test_upstream_switches_and_nested_nodes(self):
        flat = read(BRANCH)
        nodes = {n["id"]: n for n in flat["nodes"]}
        output = nodes.pop(46)
        for key in (84, 85, 87):
            nodes[key] = dict(id=key, type="ComfySwitchNode",
                              inputs=[dict(name=n) for n in ("on_false", "on_true", "switch")])
        for key, kind, value in ((79, "PrimitiveInt", 30), (86, "PrimitiveFloat", 4),
                                 (89, "PrimitiveBoolean", False)):
            nodes[key] = dict(id=key, type=kind, widgets_values=[value])
        links = [(src, dst, slot) for _, src, _, dst, slot, _ in flat["links"]
                 if dst != 46 and src != 78]
        links.extend([(73, -20, 0), (78, 84, 0), (84, 76, 0), (79, 85, 0), (86, 87, 0),
                      (85, 76, 5), (87, 76, 6), (89, 84, 2), (89, 85, 2), (89, 87, 2)])
        group = dict(id="fixture", nodes=list(nodes.values()),
                     links=[dict(origin_id=a, origin_slot=0, target_id=b, target_slot=c) for a,b,c in links])
        source = dict(nodes=[output, dict(id=90, type="fixture")], links=[[1,90,0,46,0,"IMAGE"]],
                      definitions=dict(subgraphs=[group]))
        expected = fingerprint(graph(dict(width=1024, height=1024, seed=0), ""))
        self.assertEqual(comfy_pod.branch_hash(source), expected)
        with patch.dict(nodes[75], type="PartnerAPI"):
            self.assertNotEqual(comfy_pod.branch_hash(source), expected)
        with patch.dict(nodes[79], widgets_values=[8]):
            self.assertNotEqual(comfy_pod.branch_hash(source), expected)
        with patch.dict(nodes[89], widgets_values=[True]), self.assertRaises(ValueError):
            comfy_pod.branch_hash(source)

    def test_isolation_inspects_child_capabilities_and_namespace(self):
        status = ("Uid: 65534 65534 65534 65534\nGid: 65534 65534 65534 65534\nGroups:\n"
                  "CapEff: 0\nCapPrm: 0\nCapAmb: 0\nCapInh: 0\nNoNewPrivs: 1\n")
        with patch.object(comfy_pod.os, "getresuid", create=True, return_value=(65534,)*3), \
                patch.object(comfy_pod.os, "getresgid", create=True, return_value=(65534,)*3), \
                patch.object(comfy_pod.os, "getgroups", create=True, return_value=[]), \
                patch.object(comfy_pod.socket, "if_nameindex", return_value=[(1, "lo")]), \
                patch.object(Path, "read_text", return_value=status) as read, \
                patch.object(Path, "samefile", return_value=True) as same:
            self.assertTrue(comfy_pod.isolation(123)["same_netns"])
            read.return_value = status.replace("CapEff: 0", "CapEff: 200000")
            with self.assertRaises(ValueError):
                comfy_pod.isolation(123)
            read.return_value = status
            same.return_value = False
            with self.assertRaises(ValueError):
                comfy_pod.isolation(123)

    def test_loopback_http_is_constructed_with_fixed_endpoint(self):
        with patch.object(comfy_pod, "HTTPConnection") as client:
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"ok":true}'
            self.assertEqual(comfy_pod.http("/queue"), {"ok": True})
            client.assert_called_once_with("127.0.0.1", 8188, timeout=15)
            client.return_value.close.assert_called_once()

    def test_extra_or_changed_wheel_on_disk(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        lock = [dict(name="a.whl", size=1, sha256=sha256(b"a").hexdigest())]
        (folder/"a.whl").write_bytes(b"a")
        (folder/"rogue.whl").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "unexpected wheel"):
            comfy_pod.locked_wheels(folder, lock)
        (folder/"rogue.whl").unlink()
        (folder/"a.whl").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "integrity"):
            comfy_pod.locked_wheels(folder, lock)

    def test_resource_failure_counts_partial_body(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        meter = dict(bytes=0, limit=10, next=10)
        with patch.object(comfy_pod, "build_opener") as opener:
            src = opener.return_value.open.return_value.__enter__.return_value
            src.status = 200
            src.headers = {"Content-Length": "10"}
            src.read1.side_effect = [b"1234", b""]
            with self.assertRaisesRegex(ValueError, "truncated"):
                comfy_pod.fetch(folder, dict(sha256="f"*64, size=10, url="fixture"), False, meter)
        self.assertEqual(meter["bytes"], 4)
        self.assertEqual(list(folder.iterdir()), [])
    def test_graph_changes_before_approval(self):
        def altered(pair, prompt):
            candidate = graph(pair, prompt)
            candidate["76"]["inputs"]["steps"] += 1
            return candidate
        with patch("audit.comfy_pair.graph", altered), self.assertRaisesRegex(Blocked, "template"):
            inputs(config())

    def test_node_schema_and_isolation(self):
        pair, policy = inputs(config())
        sample = report(pair, policy)
        sample["nodes"]["SaveImage"]["output"] = []
        with self.assertRaisesRegex(Blocked, "schema"):
            ready(sample, policy, pair)
        for kind, field, invalid in (("UNETLoader", "unet_name", [["another"]]),
                                     ("KSampler", "seed", ["STRING"]),
                                     ("VAEDecode", "samples", ["IMAGE"]),
                                     ("KSampler", "steps", ["INT", {"max": 10}])):
            sample = report(pair, policy)
            sample["nodes"][kind]["input"]["required"][field] = invalid
            with self.assertRaises(Blocked):
                ready(sample, policy, pair)
        for change in (dict(uid=0), dict(capabilities=1), dict(no_new_privs=False), dict(same_netns=False),
                       dict(interfaces=["lo", "eth0"])):
            sample = report(pair, policy)
            sample["isolation"].update(change)
            with self.assertRaises(Blocked):
                ready(sample, policy, pair)

    def test_expired_key_unlock_blocks_ssh(self):
        pair, policy = inputs(config())
        lease = MagicMock()
        lease.destination.return_value = {"session": "local"}
        session = dict(deadline=1000, since=1, session="local")
        target = dict(host="test", port=22, user="fixture", fingerprint="SHA256:"+"a"*43)
        clock = [300]
        def delayed(*_):
            clock[0] += 2
        with patch("audit.comfy_queue.time.time", side_effect=lambda: clock[0]), \
                patch("audit.comfy_queue.unlock", side_effect=delayed), \
                patch("audit.comfy_queue.pinned_connection") as ssh, self.assertRaises(Blocked):
            asyncio.run(connect(lease, policy, pair, target, None, None, {}, session, None))
        ssh.assert_not_called()

    def test_expired_ssh_handshake_never_sends_helper(self):
        pair, policy = inputs(config())
        lease = MagicMock()
        lease.destination.return_value = {"session": "local"}
        session = dict(deadline=1000, since=1, session="local")
        target = dict(host="test", port=22, user="fixture", fingerprint="SHA256:"+"a"*43)
        clock = [300]
        conn = MagicMock()
        conn.get_server_host_key.return_value.get_fingerprint.return_value = target["fingerprint"]
        async def late(*_):
            clock[0] += 2
            return conn
        with patch("audit.comfy_queue.time.time", side_effect=lambda: clock[0]), \
                patch("audit.comfy_queue.unlock"), patch("audit.comfy_queue.pinned_connection") as ssh:
            ssh.return_value.__aenter__.side_effect = late
            with self.assertRaisesRegex(Blocked, "Stage time"):
                asyncio.run(connect(lease, policy, pair, target, None, None, {}, session, None))
        conn.create_process.assert_not_called()

    def test_partial_download_and_return_cap(self):
        from unittest.mock import AsyncMock
        proc = MagicMock()
        proc.stdin.drain = AsyncMock()
        progress = b'{"progress":123}\n'
        proc.stdout.read = AsyncMock(side_effect=[progress, b"xxx"])
        t = Tunnel(proc, 10)
        with patch("audit.comfy_queue.MAX_RETURN", len(progress)+3), self.assertRaises(Blocked):
            asyncio.run(t.call({"inbound_bytes": 125}))
        self.assertEqual(t.used, 123)
        self.assertFalse(t.complete)
        self.assertEqual(t.received, len(progress)+3)
        self.assertEqual(proc.stdout.read.call_args.args, (3,))

    def test_late_ack_cannot_answer_cancel(self):
        from unittest.mock import AsyncMock
        proc = MagicMock()
        proc.stdin.drain = AsyncMock()
        async def read(_):
            ref = json.loads(proc.stdin.write.call_args.args[0])["request"]
            return (b'{"request":"old","payload":{"prompt_id":"old"}}\n'
                    + json.dumps(dict(request=ref, payload=dict(cancelled="new"))).encode()+b"\n")
        proc.stdout.read = read
        tunnel = Tunnel(proc, 5)
        self.assertEqual(asyncio.run(tunnel.call(dict(op="cancel", prompt_id="new"))), {"cancelled": "new"})

    def test_offline_cli_and_wheel_lock(self):
        c = config()
        wheel = dict(name="example-1-py3-none-any.whl", size=1024, sha256="f"*64,
                     license="MIT", url="https://files.pythonhosted.org/example-1-py3-none-any.whl")
        with self.assertRaises(Blocked):
            limits(dict(c, wheels=[wheel]))
        row = dict(metadata=dict(name="example", version="1"), download_info=dict(
            url=wheel["url"], archive_info=dict(hashes=dict(sha256=wheel["sha256"]))))
        release = dict(info=dict(license_expression="MIT"), urls=[dict(
            filename=wheel["name"], url=wheel["url"], size=wheel["size"], yanked=False,
            digests=dict(sha256=wheel["sha256"]))])
        self.assertEqual(build(dict(install=[row]), {}, lambda *_: release), [wheel])
        with TemporaryDirectory() as d, patch("audit.remote_comfy.GPU") as gpu:
            paths = [Path(d)/name for name in ("plan", "offer")]
            for path, obj in zip(paths, (c, offer())):
                path.write_text(json.dumps(obj), encoding="utf8")
            with redirect_stdout(StringIO()) as output:
                main(["quote", *map(str, paths)])
            self.assertIn('"total_kop"', output.getvalue())
            gpu.assert_not_called()

    def test_bad_inputs_or_changed_approval(self):
        pair, _ = inputs(config())
        answer = "SFW "+fingerprint(pair)
        approve(pair, answer)
        pair["jobs"][1]["prompt"] += "!"
        with self.assertRaises(Blocked):
            approve(pair, answer)
        for change in (dict(image=2), dict(outcome="partial"), dict(version=1),
                       dict(reviewed_tags=["nsfw"]), dict(reviewed_tags=["D:/frame"])):
            c = config()
            c["directs"][1].update(change)
            with self.assertRaises(Blocked):
                inputs(c)

    def test_integrity(self):
        c = config()
        c["wheels"] = [dict(license="unknown")]
        with self.assertRaises(Blocked):
            limits(c)
        with TemporaryDirectory() as root:
            path = Path(root)/"file"
            path.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                comfy_pod.verify(path, dict(size=3, sha256="f"*64))
        pair, _ = inputs(config())
        actual = graph(pair, "sky")
        actual["77"]["inputs"]["nested"] = {"class_type": "API"}
        with self.assertRaises(Blocked):
            settings(pair, actual, "sky", "")

    def test_budget(self):
        c = config()
        q = quote(c, offer())
        self.assertEqual(q["estimate"]["minutes"], 13)
        self.assertEqual(q["estimate"]["transfer_kop"], 39)
        self.assertEqual(q["policy"]["generations"], 2)
        c["cached"] = [f["sha256"] for f in q["policy"]["files"]]
        c["rental"]["upload_bytes"] = 4_000_000
        self.assertEqual(quote(c, offer())["estimate"]["transfer_kop"], 6)
        for key in ("stop_s", "disk_bytes", "budget_kop", "upload_bytes", "download_bytes"):
            bad = deepcopy(c)
            bad["rental"][key] = 1
            with self.assertRaises(Blocked):
                quote(bad, offer())

    def test_hardware(self):
        pair, policy = inputs(config())
        for change in (dict(free=0), dict(sockets=["00000000:1FFC"]), dict(nodes=[]),
                       dict(devices=[dict(type="cpu")]), dict(devices=[dict(type="cuda", vram_free=3)]),
                       dict(files={}), dict(used=10**11)):
            with self.assertRaises(Blocked):
                ready(dict(report(pair, policy), **change), policy, pair)

    def test_pinned_linux_profile_and_driver(self):
        c = config()
        c["wheels"] = "linux-cp312-cu128"
        c["rental"].update(upload_bytes=12*10**9, disk_bytes=40*10**9)
        policy = limits(c)
        self.assertEqual(len([f for f in policy["files"] if f["name"].endswith(".whl")]), 105)
        self.assertEqual(policy["cold_bytes"], 10710730659)
        comfy_pod.hardware("570.124.06, 11000, 8.6")
        for row in ("550.90.07, 11000, 8.6", "580.90.07, 5000, 8.6",
                    "580.90.07, 22000, 7.5", "580.90.07, 22000, 8.6\n580.90.07, 22000, 8.6"):
            with self.assertRaises(ValueError):
                comfy_pod.hardware(row)

    def test_isolation_failure_precedes_download(self):
        with TemporaryDirectory() as d, patch.object(Path, "home", return_value=Path(d)), \
                patch.object(comfy_pod, "preflight", side_effect=PermissionError), \
                patch.object(comfy_pod, "fetch") as fetch:
            with self.assertRaises(PermissionError):
                comfy_pod.prepare(Path(d), {"space": 1})
            fetch.assert_not_called()

    def test_wrong_host_does_not_start_process(self):
        pair, policy = inputs(config())
        lease = MagicMock()
        lease.destination.return_value = {"session": "local"}
        session = dict(deadline=1000, since=1, session="local")
        target = dict(host="test", port=22, user="fixture", fingerprint="SHA256:"+"a"*43)
        with patch("audit.comfy_queue.pinned_connection") as ssh, patch("audit.comfy_queue.unlock"), \
                patch("audit.comfy_queue.time.time", return_value=2):
            conn = MagicMock()
            ssh.return_value.__aenter__.return_value = conn
            conn.get_server_host_key.return_value.get_fingerprint.return_value = "wrong"
            with self.assertRaisesRegex(Blocked, "Host key"):
                asyncio.run(connect(lease, policy, pair, target, None, None, {}, session, None))
            conn.create_process.assert_not_called()


class Queue:
    sent = received = 0

    def __init__(self, fail=""):
        self.commands = []
        self.fail = fail
        self.pair, self.policy = inputs(config())

    async def call(self, body):
        self.commands.append(body)
        op = body.get("op")
        if not op:
            return report(self.pair, self.policy)
        if op == "close":
            return {"clean": True}
        uid = body["prompt_id"]
        if op == "reconcile":
            return {"queued": False}
        if op == "submit":
            if self.fail == "timeout":
                raise TimeoutError
            self.graph = body["prompt"]
            return dict(prompt_id=uid)
        if op == "history":
            history = dict(prompt=[1, uid, self.graph], status=dict(completed=True, status_str="success"),
                           outputs={"46": dict(images=[{}])})
            data = BytesIO()
            size = self.pair["width"], self.pair["height"]
            Image.new("RGB", size).save(data, format="PNG")
            raw = data.getvalue()
            corrupt = self.fail == "corrupt" and self.graph["77"]["inputs"]["text"].endswith("orange")
            return dict(history=history, png=base64.b64encode(raw[:-25] if corrupt else raw).decode(),
                        sha256=sha256(raw).hexdigest())


class Session(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.fake = Fake()
        self.now = 100
        self.gpu = GPU(self.fake, prefix_matches=lambda value: value == "fixture")
        self.lease = ComfyLease(self.gpu, self.tmp, lambda: self.now)
        self.enterContext(locked(self.lease.path.with_suffix(".nonce.lock")))
        self.beat()
        self.transport = Queue()
        self.folder = self.tmp/uuid4().hex
        self.folder.mkdir()

    def beat(self):
        with patch("audit.remote_rental.os.getpid", return_value=999999):
            return self.lease._watch_cycle("nonce")

    def action(self, action="create"):
        req = self.lease.terms_for(action, None if action == "destroy" else self.transport.policy,
                                   "accept-loss" if action == "destroy" else None)
        return self.lease.commit(req, f"comfy-{action} "+fingerprint(req))

    def test_foreign_approval_and_reprice(self):
        req = self.lease.terms_for("create", self.transport.policy)
        with self.assertRaises(Blocked):
            self.lease.commit(req, "create "+digest(req["terms"]))
        self.fake.offer["price"]["on_demand_kop_h"] += 1
        with self.assertRaises(Blocked):
            self.lease.commit(req, "comfy-create "+fingerprint(req))
        self.assertEqual(self.fake.calls, [])

    def test_lost_create_and_crashed_worker(self):
        self.fake.lose = "create"
        with self.assertRaises(Blocked):
            self.action()
        self.lease = ComfyLease(self.gpu, self.tmp, lambda: self.now)
        with self.assertRaises(Blocked):
            self.action()
        current = self.beat()
        self.lease._claim(self.lease._binding(current))
        self.assertEqual(self.beat()["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_restart_cancel_and_destroy(self):
        self.action()
        self.lease.finish("cancel")
        self.action("start")
        self.beat()
        with self.assertRaises(ConnectionError), self.lease.guard():
            raise ConnectionError
        self.action("destroy")
        self.assertEqual(self.fake.calls, ["create", "stop", "start", "stop", "destroy"])

    def test_deadline(self):
        state = self.action()
        self.now = state["deadline"]-120
        self.assertEqual(self.beat()["status"], "stopped")

    def test_prepare_deadline_without_executor(self):
        state = self.action()
        self.now = state["since"] + state["quote"]["plan"]["prepare_s"]
        self.assertEqual(self.beat()["reason"], "prepare_deadline")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_cold_prepare_deadline_precedes_visibility_with_stalled_utc(self):
        mono = 1000
        self.lease.monotonic = lambda: mono
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown outcome"):
            self.action()
        mono += self.transport.policy["rental"]["prepare_s"]
        with patch("audit.remote_rental.time.sleep", side_effect=AssertionError):
            result = self.beat()
        self.assertEqual((result["reason"], result["status"]), ("prepare_deadline", "stopped"))
        self.assertNotIn("monitor_failure", result)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_cold_monitor_respects_original_monotonic_prepare_deadline(self):
        mono = 1000
        self.lease.monotonic = lambda: mono
        state = self.action()
        self.beat()
        self.lease = ComfyLease(self.gpu, self.tmp, lambda: self.now)
        self.lease.monotonic = lambda: mono
        mono += state["quote"]["plan"]["prepare_s"]
        result = self.beat()
        self.assertEqual((result["reason"], result["status"]), ("prepare_deadline", "stopped"))
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_prepare_deadline_with_watch_anchor(self):
        state = self.action()
        self.now = state["since"] + state["quote"]["plan"]["prepare_s"] - 1
        self.beat()
        self.now += 1
        result = self.beat()
        self.assertEqual(result["reason"], "prepare_deadline")
        self.assertNotIn("monitor_failure", result)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_prepare_deadline_preempts_watch_retry(self):
        state = self.action()
        self.now = state["since"] + state["quote"]["plan"]["prepare_s"] - 1
        self.beat()
        reconcile = self.lease.reconcile
        def outage(**kwargs):
            if self.fake.calls == ["create"]:
                raise TimeoutError
            return reconcile(**kwargs)
        with patch.object(self.lease, "reconcile", outage), \
                patch("audit.remote_rental.time.sleep", side_effect=AssertionError):
            result = self.beat()
        self.assertEqual(result["reason"], "prepare_deadline")
        self.assertEqual(result["watch_recovery"]["outcome"], "prepare_deadline")
        self.assertNotIn("monitor_failure", result)
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_prepare_deadline_while_creating(self):
        state = self.action()
        self.fake.nodes[0].update(status="creating", desired_state="running")
        with self.lease.locked() as current:
            current.update(status="unknown", pending="create")
        self.now = state["since"] + state["quote"]["plan"]["prepare_s"] - 1
        self.assertEqual(self.beat()["status"], "unknown")
        self.assertEqual(self.fake.calls, ["create"])
        self.now += 1
        self.assertEqual(self.beat()["reason"], "prepare_deadline")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_prepare_deadline_after_lost_create_response(self):
        self.fake.lose = "create"
        with self.assertRaisesRegex(Blocked, "Unknown"):
            self.action()
        self.fake.nodes[0].update(status="creating")
        with self.lease.locked() as state:
            self.assertNotIn("compatible", state)
            self.assertIsNone(self.lease._stop_reason(state, self.now))
        self.now += self.transport.policy["rental"]["prepare_s"]
        with self.lease.locked() as state:
            self.assertEqual(state["status"], "unknown")
            self.assertEqual(self.lease._stop_reason(state, self.now), "prepare_deadline")
        self.assertEqual(self.beat()["reason"], "prepare_deadline")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_prepared_session_survives_prepare_deadline(self):
        state = self.action()
        self.beat()
        with locked(self.tmp/"executor.lock"), self.lease.guard(expected=self.lease._binding(state)):
            self.lease.prepared(state["session"])
            deadline = state["since"] + state["quote"]["plan"]["prepare_s"]
            while self.now < deadline:
                self.now = min(self.now + 8, deadline)
                self.assertEqual(self.beat()["status"], "running")
            self.assertEqual(self.fake.calls, ["create"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_unconfirmed_stop_holds_back_manifest(self):
        self.fake.lose = "before"
        with self.assertRaisesRegex(Blocked, "Stop unknown"):
            self.run_pair()
        with self.assertRaisesRegex(Blocked, "Stop unconfirmed"):
            seal(self.lease, self.folder)
        self.assertFalse((self.folder/"manifest.json").exists())
        self.fake.nodes[0].update(status="stopped", desired_state="stopped")
        self.assertEqual(seal(self.lease, self.folder)["status"], "stopped")
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def run_pair(self, fail=""):
        q = self.transport
        q.fail = fail
        self.action()
        self.beat()
        with self.lease.guard():
            session = self.lease.binding(q.policy)["session"]
            asyncio.run(execute(self.folder, q.pair, q.policy, q, dict(session=session, jobs=[]),
                                lambda: None, lambda stage: 30, root=self.tmp))

    def test_pair(self):
        self.run_pair()
        self.assertFalse((self.folder/"manifest.json").exists())
        stop = seal(self.lease, self.folder)
        self.assertEqual(stop["disk_kop_h"], 10)
        self.assertFalse(stop["billing_unverified"])
        manifest = read(self.folder/"manifest.json")
        a, b = manifest["jobs"]
        self.assertEqual(a["settings"], b["settings"])
        self.assertAlmostEqual(a["settings"]["width"]/a["settings"]["height"], 1.5, places=1)
        sent = self.transport.commands
        for hidden in ("secret.png", "direct-1", "version", "reviewed_tags", '"image":', '"size": 1800'):
            self.assertNotIn(hidden, json.dumps(sent))
        first, second = [deepcopy(c["prompt"]) for c in sent if c.get("op") == "submit"]
        self.assertNotEqual(first["77"]["inputs"].pop("text"), second["77"]["inputs"].pop("text"))
        self.assertEqual(first, second)
        self.assertEqual(sent[-1]["op"], "close")

    def test_unverified_billing_is_not_a_confirmed_total(self):
        self.run_pair()
        self.fake.nodes[0]["cost_so_far_kop"] = 91
        self.assertEqual(self.lease.reconcile()["cost_kop"], 91)
        self.fake.nodes[0]["cost_so_far_kop"] = 12
        stop = seal(self.lease, self.folder)
        self.assertEqual(stop["status"], "stopped")
        self.assertTrue(stop["billing_unverified"])
        self.assertIsNone(stop["cost_kop"])
        self.assertEqual(stop["last_verified_cost_kop"], 91)
        receipt = read(self.tmp/"receipts"/(self.folder.name+".json"))
        self.assertTrue(receipt["billing_unverified"])
        self.assertEqual(receipt["hashes"]["stop.json"], sha256((self.folder/"stop.json").read_bytes()).hexdigest())

    def test_state_is_never_an_import_authority(self):
        self.run_pair()
        (self.folder/"state.json").write_text('{"jobs":[]}')
        seal(self.lease, self.folder)
        self.assertEqual(len(read(self.folder/"manifest.json")["jobs"]), 2)

    def test_history_changed_before_stop_receipt(self):
        self.run_pair()
        (self.folder/"A.history.json").write_text("{}")
        with self.assertRaisesRegex(Blocked, "Changed result"):
            seal(self.lease, self.folder)
        self.assertFalse((self.tmp/"receipts"/(self.folder.name+".json")).exists())

    def test_post_rechecks_both_graphs(self):
        self.transport.policy["graphs"][1] = "0"*64
        with self.assertRaisesRegex(Blocked, "Unapproved graph"):
            self.run_pair()
        self.assertNotIn("submit", [c.get("op") for c in self.transport.commands])

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            self.run_pair("timeout")
        sent = self.transport.commands
        self.assertEqual([x.get("op") for x in sent], [None, "submit", "reconcile", "cancel", "close"])
        self.assertEqual(sent[1]["prompt_id"], sent[2]["prompt_id"])
        self.assertEqual(self.fake.calls, ["create", "stop"])

    def test_partial(self):
        with self.assertRaisesRegex(Blocked, "integrity"):
            self.run_pair("corrupt")
        seal(self.lease, self.folder)
        self.assertEqual(len(read(self.folder/"manifest.json")["jobs"]), 1)
        self.assertFalse((self.folder/"B.png").exists())
