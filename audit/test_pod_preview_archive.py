"""Final CUDA search slot -> V2 import -> operator preview on the same ledger."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from http.client import HTTPResponse
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from audit.test_pod_archive import full_row
from manager import pod_api, pod_client, pod_preparation
from manager.optimizer_contract import digest as content_hash, snapshot_digest
from manager.pod_archive import import_archive
from manager.pod_archive_check import _evidence_hash
from manager.pod_archive_wire import ledger
from manager.pod_preview_client import PreviewPermit, receive
from manager.pod_transport import HTTPProtocol
from manager.pod_upload import upload
from Scripts.artifact_store import computation_key
from Scripts.optimizer_parity import frame_signature
from wdv3_server import cuda_service, inference, lifecycle_cuda, report_preview as wire
from wdv3_server.archive_stream import V2
from wdv3_server.contract import Plan, digest
from wdv3_server.cuda_preview import PreviewBinding
from wdv3_server.manifest import Memory, Original, schedule
from wdv3_server.prepare import identity
from wdv3_server.receipts import Environment
from wdv3_server.test_cuda_service import WD_CONFIG
from wdv3_server.test_lifecycle_cuda import template
from wdv3_server.test_resident_models import FakeCalc


OWNER, RUN, SPLIT = "operator", "4" * 32, "c" * 32
MAX_ARCHIVE = 8 << 20


class MemoryHTTP(HTTPProtocol):
    def __init__(self, api, node, token):
        self.api, self.node, self.token = api, node, token
        self.paths = []

    def body(self, path, request, reply):
        return reply.content

    @contextmanager
    def response(self, method, path, headers, blocks, size, seconds):
        self.paths.append(path)
        fields = dict(line.split(": ", 1) for line in headers.splitlines() if line)
        fields["Authorization"] = "Bearer " + self.token
        request = b"".join(blocks)
        reply = self.api.request(method, path, headers=fields, content=request)
        head = f"HTTP/1.1 {reply.status_code} Reply\r\n".encode("ascii")
        for name, value in reply.headers.raw:
            head += name + b": " + value + b"\r\n"
        body = self.body(path, request, reply)
        sock = SimpleNamespace(makefile=lambda *_: BytesIO(head + b"\r\n" + body))
        with HTTPResponse(sock, method=method) as parsed:
            parsed.begin()
            yield parsed


def available():
    return Memory(4 << 30, 2 << 30)


def model_row(spec, index, facts, rgb, wd):
    """Rebind the single-label 2x1 fixture to the staged pixels and WD files."""
    row = full_row(spec, index)
    row.update(identity=facts, rgb_sha256=rgb)
    row["raw"]["model"]["identity"] = wd
    size = [facts["width"], facts["height"]]
    pixels = computation_key("pixels", dict(size=size, mode="RGB", pixels=rgb,
                                             decode="exif-rgb-white-alpha-v1"))
    frame, = row["raw"]["frames"]
    for record in (frame, row["result"]):
        record.update(pixel_identity=pixels, image_id=_evidence_hash([rgb, size]))
    stage, = row["stages"]
    stage["inputs"] = dict(pixels=pixels)
    key = computation_key("wd_full", dict(inputs=stage["inputs"], dependencies=[], model=wd))
    stage.update(computation_key=key, artifact_id=content_hash(dict(
        schema_version=1, computation_key=key, stage="wd_full", **stage["publication"],
        dependencies=[], blobs={}, payload=frame["full_image"])))
    row["parity"] = frame_signature(row["result"])
    return row


class SearchFixture(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, dict.fromkeys(
            ("torch", "timm", "ultralytics", "Scripts.optimizer_executor"))))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        wd = self.root / "vit"
        wd.mkdir()
        self.weights = wd / "model.safetensors"
        self.weights.write_bytes(b"synthetic WD")
        self.labels = wd / "selected_tags.csv"
        self.labels.write_bytes(b"name,category\nbow,0\n")
        (wd / "config.json").write_text(json.dumps(dict(WD_CONFIG, tags=["bow"], num_classes=1)))
        weights = sha256(self.weights.read_bytes()).hexdigest()
        vocabulary = sha256(self.labels.read_bytes()).hexdigest()
        self.wd = dict(files={"weights": weights, "selected_tags.csv": vocabulary},
                       weights_sha256=content_hash({"weights": weights}))

        config = template("search")
        limits = config["limits"]
        env = self.env = Environment("pod", "example ssh-ed25519 AAAA", 8189,
                                     "1" * 32, digest("volume"))
        limits.update(node=env.node, environment=env.commitment)
        self.enterContext(patch.object(lifecycle_cuda, "MODELS_ROOT", self.root))
        self.enterContext(patch.object(cuda_service, "_check_isolation", return_value=env))
        self.enterContext(patch.object(cuda_service, "_version_pin", return_value=digest("versions")))
        self.enterContext(patch.object(cuda_service, "available_memory", available))

        def local(slot):
            return dict(slot, volume=str(self.root),
                        directory=str(self.root / slot["grants"]["plans"][0] / "export"),
                        settings=dict(slot["settings"], wd_models={"vit": str(wd)}))

        build = cuda_service.build_app

        def mounted(slot, journal, **options):
            self.assertEqual(journal.parent.name, slot["grants"]["plans"][0])
            return build(local(slot), self.root / journal.parent.name / journal.name, **options)

        self.enterContext(patch.object(cuda_service, "build_app", mounted))
        entries, facts = [], []
        for i, item in enumerate(config["slots"][0]["entries"]):
            path = self.root / item["ref"]
            with Image.new("RGB", (2, 1), (i, 80, 120)) as image:
                image.save(path, "PNG")
            data = path.read_bytes()
            entry = Original(item["ref"], sha256(data).hexdigest(), len(data), "png", 2, 1)
            entries.append(entry)
            facts.append(identity(BytesIO(data), entry, available))
        entries = tuple(entries)
        inputs = tuple(e.commitment for e in entries)
        limits["search_inputs_sha256"] = digest(inputs)
        for index, slot in enumerate(config["slots"]):
            slot["settings"]["wd_models"] = {"vit": "/models/vit"}
            profile, = slot["profiles"]
            profile["tagger"] = dict(model="vit", weights_sha256=weights, labels_sha256=vocabulary)
            profile["full"]["gen_threshold"] = .5 if index else .6
            plan = replace(Plan(**slot["plan"]), inputs=inputs, ends=schedule(entries),
                           profiles_sha256=digest(slot["profiles"]), vocabulary_sha256=vocabulary)
            slot.update(entries=list(map(asdict, entries)), plan=asdict(plan),
                        directory=f"/state/{plan.sha256}/export")
            slot["grants"]["plans"] = [plan.sha256]
            raw = local(slot)
            del raw["token"], raw["journal_id"]
            slot["journal_id"] = cuda_service.init_journal(raw, self.root / plan.sha256 / "jobs.sqlite")

        self.spec = inference.Inference(plan, entries, tuple(slot["profiles"]))
        self.grants = slot["grants"]
        last = entries[-1]
        self.frame_id = f"{len(entries)}.png"
        frame = wire.Frame(last.ref, content_hash(self.frame_id), last.image_sha256,
                           facts[-1]["pixel_sha256"], last.width, last.height)
        selection = wire.BeforeReplay(plan.sha256, plan.split_sha256, digest(RUN),
                                      digest("split-id"), digest("search"), (frame,))
        self.binding = PreviewBinding(
            selection=selection, plan_sha256=plan.sha256, journal_id=slot["journal_id"],
            node=env.node, environment=env.commitment,
            token_sha256=sha256(slot["token"].encode("ascii")).hexdigest(),
            preview_token=digest("preview"), key=b"p" * 32)
        backend = lifecycle_cuda.CudaInference(config, preview=self.binding)
        self.addCleanup(backend.close)
        backend.warm()
        self.enterContext(patch.object(inference, "_series", self.series))
        app = backend.app(len(backend.plans) - 1, plan)
        api = self.enterContext(TestClient(app, base_url="http://127.0.0.1"))
        transport = MemoryHTTP(api, env.node, slot["token"])
        session = pod_client.Session(plan.protocol, env.node, plan.session_id, plan.generation,
                                     slot["journal_id"], plan.role, 20, 10, config["deadline"])
        path = self.root / "operator.sqlite"
        self.ref, = pod_client.provision(path, session, [pod_client.Plan(plan.sha256, 10, OWNER, RUN)])
        approval = self.catalog(plan, entries, facts)
        lease = SimpleNamespace(active=lambda current: current == session)
        self.client = pod_client.PodClient(path, session, lease, transport, approval=approval)

    def catalog(self, plan, entries, facts):
        # Supply only catalog reads and preparation evidence. Real search_entries
        # compares a live, nonce-bound environment response to the independent pin.
        catalog = object()
        scope = SimpleNamespace(split_id=SPLIT, run_id=RUN)
        access = SimpleNamespace(catalog=catalog, grants={OWNER: dict(split_id=SPLIT)})
        candidates = [SimpleNamespace(post_id=i, original=e) for i, e in enumerate(entries, 1)]
        inventory = SimpleNamespace(candidates=candidates, vocabulary_sha256=plan.vocabulary_sha256)
        challenge = SimpleNamespace(isolation_sha256=digest("isolation"))
        campaign = SimpleNamespace(inventory=inventory, requests=(SimpleNamespace(challenge=challenge),))
        frames = [dict(id=f"{i}.png", label_status="none", image_sha256=f["image_sha256"],
                       pixel_sha256=f["pixel_sha256"], width=f["width"], height=f["height"])
                  for i, f in enumerate(facts, 1)]
        source = dict(schema_version=1, frames=frames, vocabulary_sha256=plan.vocabulary_sha256)
        record = dict(body='{"pod_preparation":{}}', manifest_digest=plan.split_sha256,
                      source_digest=snapshot_digest(source))
        seal = dict(search_environment=asdict(self.env), isolation=challenge.isolation_sha256,
                    decisions=content_hash([]))

        def search_scope(current, name, *, write, surface):
            self.assertIs(current, access)
            self.assertEqual((name, surface), (OWNER, "queue"))
            return nullcontext((catalog, scope, RUN))

        self.enterContext(patch.object(pod_api, "search_access", search_scope))
        self.enterContext(patch.object(pod_api, "access_from_storage", return_value=access))
        data = pod_preparation.data
        self.enterContext(patch.object(data, "_bound_run", return_value={"id": RUN}))
        self.enterContext(patch.object(data, "assert_search_open", return_value=None))
        self.enterContext(patch.object(data, "_split", return_value=record))
        self.enterContext(patch.object(data, "_eligible_frames", return_value=list(zip(
            frames, (e.ref for e in entries), strict=True))))
        self.enterContext(patch.object(pod_preparation, "check_seal", return_value=seal))
        self.enterContext(patch.object(pod_preparation, "_verified", return_value=(source, [], {})))
        self.enterContext(patch.object(pod_preparation, "_evidence", return_value=[(None, {"frames": facts})]))
        return pod_api.Approval(catalog, campaign, (), {self.ref: (plan, self.grants)}, access)

    def series(self, spec, settings, workspace, free, open_input, pins, directory,
               out, progress, cancelled, event, hooks, resident):
        calc = FakeCalc({"wd": 0}, self.wd, self.weights, ())
        resident.begin_portion([calc], role=spec.plan.role, device=settings["device"])
        try:
            out.section("header", dict(schema=V2, **asdict(spec)))
            for index, entry in enumerate(spec.entries):
                with open_input(entry.ref) as stream:
                    data = stream.read()
                facts = identity(BytesIO(data), entry, free)
                with Image.open(BytesIO(data)) as image:
                    rgb = sha256(image.tobytes()).hexdigest()
                calc.simulate(images=1)
                out.row(model_row(spec, index, facts, rgb, self.wd))
                progress(index + 1)
            out.section("end", dict(end=spec.plan.sha256, counters=[calc.counters]))
            return [calc]
        except BaseException:
            resident.abort_portion([calc])
            raise

    def submit_search(self):
        client, ref, plan = self.client, self.ref, self.spec.plan
        for entry in self.spec.entries:
            upload(client, ref, plan, entry, self.root / entry.ref, grant=OWNER)

        def call(action):
            return client.call(ref, action, grant=OWNER, run=RUN)

        state = call("submit")
        deadline = monotonic() + 30
        while state["state"] in ("queued", "running") and monotonic() < deadline:
            sleep(.02)
            state = call("status")
        self.assertEqual(state["state"], "completed", state)
        self.assertEqual(call("result")["result"], {"processed": len(self.spec.entries)})

    def check_archive(self, receipt):
        client, ref, plan = self.client, self.ref, self.spec.plan
        final = self.root / "import" / plan.sha256
        self.assertEqual(json.loads((final / "receipt.json").read_bytes()), receipt)
        self.assertEqual(receipt["status"], "imported")
        self.assertEqual(receipt["plan"], plan.sha256)
        self.assertEqual(receipt["journal"], client.session.journal_id)
        self.assertEqual([r["end"] for r in receipt["ranges"]], list(plan.ends))
        with ledger(client, ref, OWNER, RUN) as (db, row):
            job = row["remote"]
            self.assertEqual((row["state"], job), ("completed", receipt["job"]))
            link = json.loads(row["result"])
            self.assertEqual(link, receipt["link"])
            self.assertEqual(link["schema"], V2)
            self.assertEqual(link["sha256"], sha256((final / "archive.jsonl").read_bytes()).hexdigest())
            pin, saved = db.execute("SELECT pin,state FROM archive_transfer WHERE ref=?", (ref,)).fetchone()
            self.assertEqual(pin, receipt["pin"])
            self.assertEqual(json.loads(saved)["receipt"], digest(receipt))
        return job

    def expected_packet(self):
        return wire.produce(self.binding.selection, plan=self.spec.plan, grant=self.grants,
                            entries=self.spec.entries, key=self.binding.key, available=available,
                            open_original=lambda key: (self.root / key).open("rb"))


class PreviewArchive(SearchFixture):
    def test_import_then_claim_final_search_preview(self):
        self.submit_search()
        client, ref, plan = self.client, self.ref, self.spec.plan
        receipt = import_archive(client, ref, self.spec, root=self.root / "import", vocabulary=self.labels,
                                 maximum=MAX_ARCHIVE, traffic_limit=MAX_ARCHIVE, grant=OWNER, schema=V2)
        job = self.check_archive(receipt)
        token = self.binding.preview_token
        permit = PreviewPermit(client.session, ref, OWNER, RUN, job, plan.sha256,
                                sha256(token.encode("ascii")).hexdigest(), wire.MAX_PACKAGE,
                                monotonic() + 10)
        packet = receive(client, permit, token=token)
        self.assertEqual(packet, self.expected_packet())
        with ledger(client, ref, OWNER, RUN) as (db, row):
            claim = db.execute("SELECT job,token_sha256 FROM preview_claims WHERE ref=?", (ref,)).fetchone()
            self.assertEqual(tuple(claim), (job, permit.token_sha256))
        with self.assertRaises(pod_client.Denied):
            receive(client, permit, token=token)
        self.assertEqual(client.transport.paths.count(f"/v1/jobs/{job}/report-preview"), 1)
