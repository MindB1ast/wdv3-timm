import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit.remote_import import ImportSession, MAX_RECORD, events, raw_scores
from audit.remote_package import WD, YOLO, build_package, canonical
from audit.test_remote_cuda import metadata
from audit.test_remote_package import fixture
from Scripts.artifact_store import ArtifactStore, canonical_bytes, sha256
from Scripts.inference_plan import model_identity
from Scripts.optimizer_executor import CandidateExecutor


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = self.base = Path(tmp.name)
        self.job, self.search = fixture(base, case=self)
        bundle = self.bundle = base / "bundle"
        pin = build_package(bundle, pilot=self.job)["plan_sha256"]
        self.plan = json.loads((bundle/"plan.json").read_bytes())
        self.store = ArtifactStore(base, base/"local")
        self.remote = ArtifactStore(bundle/"inputs", bundle/"results")
        self.enterContext(patch("Scripts.optimizer_executor._preflight_wd", metadata))
        executor = CandidateExecutor(self.remote, device="cuda", wd_models={WD: bundle/"models/wd"},
                                     yolo_models={n: bundle/"models"/n for n in YOLO.values()})
        actions = executor.plan_series(self.plan["profiles"], self.plan["frames"])["actions"]
        engines = model_identity(actions[0]["model"])["engines"]
        self.transformers = engines["transformers"]
        packages = {n.lower(): engines[n] for n in ("torch", "Pillow", "timm", "ultralytics")}
        self.permit = dict(operation="remote-cuda-v1", device="cuda", package_sha256=pin,
                           limits=self.plan["limits"], environment=dict(packages=packages,
                                                                       transformers=self.transformers),
                           initial_keys={a["computation_key"]: a["model_key"] for a in actions})
        self.approval = sha256(canonical(self.permit))
        self.session = self.open()
        self.log = bundle/"cuda.jsonl"
        self.event(event="consumed", permit=self.permit, digest=self.approval)
        self.scores = dict(general={"bow": .75}, character={}, ratings={})
        self.row = dict(region_id=0, bbox=[0, 0, 2, 2], class_id=0, confidence=.9)

    def open(self):
        return ImportSession(self.store, self.bundle, self.permit, self.approval)

    def event(self, **row):
        with self.log.open("ab") as out:
            out.write(canonical(row) + b"\n")

    def record(self, key, payload, **changes):
        stage = self.session.expected[key]["stage"]
        ref = self.remote.publish(self.remote.claim(key, refresh=True), stage, payload)
        raw = canonical_bytes(dict(self.remote.load(ref), **changes))
        return key, sha256(raw), raw

    def populate(self):
        actual = {}
        for i, source in enumerate(("person", "face", None), 1):
            keys = [k for k, s in self.session.expected.items()
                    if (s["source"] or {}).get("name") == source]
            loader = "yolo" if source else "wd"
            actual[loader+"_load"] = actual.get(loader+"_load", 0)+1
            if source:
                actual["yolo_warmup"] = i
            self.event(event="reserved", keys=keys, loads=i, warmups=min(i, 2),
                       calls=sum(actual.values())+len(keys), crops=0 if source else len(keys)-4)
            for key in keys:
                payload = dict(regions=[self.row] if source == "person" else []) if source else self.scores
                _, ref, _ = self.record(key, payload)
                op = loader+"_inference"
                actual[op] = actual.get(op, 0)+1
                self.event(event="published", key=key, artifact_id=ref, actual=actual)
            self.session.ingest(self.bundle)
        return self.session.snapshot()


class ImportTest(Fixture):
    def test_swapped_crop_parents_even_with_matching_receipt(self):
        from Scripts.remote_snapshot import snapshot
        data = snapshot(self.store, self.populate(), verify=True)
        parents = data["parents"]
        a, b = list(parents)[:2]
        parents[a], parents[b] = parents[b], parents[a]
        raw = canonical_bytes(data)
        ref = self.store.put_blob(raw)
        (self.store.root/"import-receipts"/ref).write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "crop dependency"):
            snapshot(self.store, ref, verify=True)

    def test_same_pixels_multiple_region_dependencies(self):
        from Scripts.remote_snapshot import snapshot
        key = next(k for k, s in self.session.expected.items()
                   if (s["source"] or {}).get("name") == "person")
        rows = [self.row, dict(self.row, region_id=1)]
        self.session._accept(*self.record(key, dict(regions=rows)))
        crop, = [k for k,s in self.session.expected.items() if s["stage"] == "wd_crop"]
        self.session._accept(*self.record(crop, self.scores))
        data = snapshot(self.store, self.session.snapshot(), verify=True)
        self.assertEqual(list(data["parents"]), [crop])
        self.assertEqual([(edge[2],edge[3]) for edge in data["parents"][crop]], [(key,0),(key,1)])

    def test_transformers_pin(self):
        for version in (None, "5.1.0"):
            executor = CandidateExecutor(self.remote, device="cuda", wd_models={WD: self.bundle/"models/wd"},
                                         yolo_models={n: self.bundle/"models"/n for n in YOLO.values()})
            packages = self.permit["environment"]["packages"]
            with patch("Scripts.inference_plan.package_version",
                       side_effect=lambda n: version if n == "transformers" else packages[n.lower()]):
                actions = executor.plan_series(self.plan["profiles"], self.plan["frames"])["actions"]
            self.permit.update(initial_keys={a["computation_key"]: a["model_key"] for a in actions})
            self.permit["environment"]["transformers"] = version
            self.approval = sha256(canonical(self.permit))
            self.assertEqual(self.open().producer["full"]["engines"]["transformers"], version)
        self.permit["environment"].pop("transformers")
        self.approval = sha256(canonical(self.permit))
        with self.assertRaisesRegex(ValueError, "transformers"):
            self.open()
    def test_disconnect_keeps_verified_prefix(self):
        from audit.remote_import_cli import Progress
        from audit.test_remote_end_to_end import Node
        from Scripts.remote_snapshot import snapshot
        self.populate()
        node = Node(self.base/"node")
        node.path = self.base
        progress = Progress(self.store, self.bundle, self.approval)
        progress.session = self.open()
        target = self.base/("wdv3-"+self.permit["package_sha256"])
        self.bundle.rename(target)
        progress.session.bundle = target
        second = list(self.session.origins.values())[1]
        original = node.lstat

        async def broken(name):
            if second in name:
                raise ConnectionError
            return await original(name)

        node.lstat = broken
        with self.assertRaises(ConnectionError):
            asyncio.run(progress(node, self.permit, self.approval))
        data = snapshot(self.store, progress.ref, verify=True)
        self.assertEqual(list(data["stages"]), list(self.session.pins)[:1])

    def test_partial_replay_and_conflict(self):
        pin = self.populate()
        self.assertEqual(len(self.session.parents), 4)
        self.assertEqual(pin, self.open().ingest(self.bundle))
        key = next(iter(self.session.parents))
        old = self.session.pins[key]
        self.assertEqual(self.session._accept(*self.record(key, self.scores)), old)
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.session._accept(*self.record(key, dict(self.scores, general={"bow": .2})))
        self.assertEqual(self.store.lookup(key)["artifact_id"], old)
        self.assertNotEqual(old, self.session.origins[key])

    def test_invalid_records(self):
        key = next(k for k, s in self.session.expected.items() if s["stage"] == "yolo_geometry")
        for row in (dict(self.row, bbox=[0, 0, 999, 1]), dict(self.row, mask_blob="a"*64),
                    dict(self.row, region_id=1), dict(self.row, confidence=False)):
            with self.assertRaises(ValueError):
                self.session._accept(*self.record(key, dict(regions=[row])))
        good = dict(regions=[])
        for args in (self.record(key, good, dependencies=["a"*64]), self.record(key, good, blobs={"mask": "a"*64}),
                     (key, "a"*64, b"broken"), (key, "a"*64, b"x"*(MAX_RECORD+1)),
                     (key, "../path", b"x"), self.record(key, good, stage="wd_crop")):
            with self.assertRaises(ValueError):
                self.session._accept(*args)
        self.assertEqual(self.store.lookup(key)["status"], "missing")
        self.event(event="reserved", keys=[key])
        self.event(event="published", key=key, artifact_id="../foo")
        with self.assertRaises(ValueError):
            list(events(self.log.read_bytes(), self.approval, self.session.expected))

    def test_journal_required(self):
        self.assertFalse(hasattr(self.session, "accept"))
        key = next(k for k, s in self.session.expected.items() if s["stage"] == "yolo_geometry")
        _, ref, _ = self.record(key, dict(regions=[]))
        head = self.log.read_bytes()
        reserve = dict(event="reserved", keys=[key], calls=3, loads=1, crops=0, warmups=1)
        publish = dict(event="published", key=key, artifact_id=ref,
                       actual=dict(yolo_load=1, yolo_warmup=1, yolo_inference=1))
        for rows in ([publish], [reserve, dict(publish, actual={})],
                     *([dict(reserve, **{k: 0 if k != "crops" else 1}), publish]
                       for k in ("calls", "loads", "warmups", "crops"))):
            self.log.write_bytes(head)
            for row in rows:
                self.event(**row)
            with self.assertRaises(ValueError):
                self.session.ingest(self.bundle)
            self.assertEqual(self.store.lookup(key)["status"], "missing")

        for field in ("max_model_calls", "max_model_loads", "max_crops"):
            limits = dict(self.permit["limits"], **{field: 1})
            permit = dict(self.permit, limits=limits)
            approval = sha256(canonical(permit))
            keys = [sha256(bytes([i])) for i in range(2)]
            expected = {k: dict(stage="wd_crop", model_key="wd") for k in keys}
            rows = [dict(event="consumed", permit=permit, digest=approval)]
            for i, k in enumerate(keys, 1):
                rows.extend([dict(event="reserved", keys=[k], calls=2*i, loads=i, crops=i, warmups=0),
                             dict(event="published", key=k, artifact_id=ref,
                                  actual=dict(wd_load=i, wd_inference=i))])
            with self.assertRaisesRegex(ValueError, "counters"):
                list(events(b"".join(canonical(r)+b"\n" for r in rows), approval, expected))

    def test_scores_and_crop_binding(self):
        labels = [("general", "z"), ("general", "a")]
        self.assertEqual(raw_scores(dict(self.scores, general=dict(a=.2, z=.8)), labels), [.8, .2])
        for value in (float("nan"), 1.1, True, None):
            with self.assertRaises(ValueError):
                raw_scores(dict(self.scores, general={"bow": value}), self.session.labels)
        with self.assertRaises(ValueError):
            raw_scores(self.scores, labels)
        key = next(iter(self.session.expected))
        _, ref, raw = self.record(key, self.scores, computation_key="0"*64, stage="wd_crop")
        with self.assertRaisesRegex(ValueError, "crop"):
            self.session._accept("0"*64, ref, raw)
