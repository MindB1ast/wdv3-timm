"""Synthetic, sealed 4+1; no model, SSH, provider or private inputs."""
import sys
import unittest
from unittest.mock import patch

from manager import optimizer_data
from Scripts.remote_snapshot import snapshot
from Scripts.optimizer_executor import CandidateExecutor
from audit import cohort_registry as registry, cohort_search_replay as adapter
from audit import remote_package as pkg, remote_cuda as cuda, test_remote_cohort as fixture
from audit._cohort_replay_fixture import definitions
from audit.remote_import import ImportSession
from audit.test_remote_package import sha


class Integration(unittest.TestCase):
    prepare = fixture.Batch.prepare

    def manager_replay(self, ref, profile, versions):
        from manager.optimizer_contract import digest
        from manager.optimizer_store import OptimizerStore
        from manager.optimizer_queue import LocalWorker, OptimizerQueue
        from manager.catalog import Catalog
        from Scripts.optimizer_queue_worker import _execute
        from audit.test_optimizer_queue import change
        from audit.test_optimizer_store import plan

        worker = LocalWorker(sys.executable, **self.job["settings"], store_path=self.store.root,
                             attempt_seconds=90, mode="reuse_only", verify_versions=True, remote_snapshot=ref)
        store = OptimizerStore(Catalog(self.job["catalog"]))
        queue = OptimizerQueue(store, worker)
        job = dict(plan(), profile=dict(profile, full=dict(profile["full"], gen_threshold=.4)),
                   snapshot=self.search)
        job["bounds"]["detectors"] = ["person", "face"]
        job["hypothesis"]["targets"]["detectors"] = ["person"]
        job["hypothesis"]["changes"] = change(.15)
        job["budget"].update(max_seconds=100, max_candidates=4, max_attempts=4, max_cost=0)
        run = store.create_run(job, split_id=self.job["split"], versions=versions)["id"]
        # Skip only the subprocess for the interpreter fingerprint.
        with patch.object(worker, "current_versions", return_value=versions):
            queue.enqueue(run, [change(.15)])
            state, request = queue._prepare(run)
        self.assertEqual(state, "dispatch")
        report = _execute(request, digest(request))
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["frames"]), 5)
        self.assertFalse(any(report["costs"]["model_calls"].values()))

    def test_complete_replay_and_refusals(self):
        seal = optimizer_data.seal_split

        def labelled(db, source, **options):
            for f in source["frames"]:
                f.update(group=f["id"], label_status="unverified",
                         label_sha256=sha(("bow "+f["id"]).encode()))
            split = seal(db, source, **options)
            self.other = "f"*32
            db.execute("INSERT INTO optimizer_split_frames(split,ref,frame_id,group_key,part,image_sha256,"
                       "label_sha256,frame_body) SELECT ?,lower(hex(randomblob(16))),frame_id,group_key,part,"
                       "image_sha256,label_sha256,frame_body FROM optimizer_split_frames "
                       "WHERE split=? AND part='search'", (self.other, split))
            db.execute("INSERT INTO optimizer_splits(id,source_digest,closed_snapshot,manifest_digest,body,author) "
                       "SELECT ?,source_digest,closed_snapshot,manifest_digest,body,author FROM optimizer_splits "
                       "WHERE id=?", (self.other, split))
            return split

        with patch.object(optimizer_data, "seal_split", labelled):
            fixture.Batch.setUp(self)
        self.enterContext(patch.object(adapter, "DEFINITIONS", definitions(self.base)))
        labels = self.base/"labels"
        registry.append(labels, {f["id"]: dict(general=["bow", f["id"]]) for f in self.search["frames"]})
        request = dict(schema="search-replay-v1", base=self.job, labels=str(labels),
                       labels_sha256=sha(labels.read_bytes()), control_groups=1, portions=[])
        for i in (0, 1):
            plan = self.prepare(i)
            directory = self.base/f"local{i}"
            pin = pkg.build_package(directory, cohort=self.batch)["plan_sha256"]
            if i == 0:
                request["campaign_sha256"] = registry.init(self.batch, directory, pin, self.store.root)
                request["local_sha256"] = adapter.version(directory)
                with self.assertRaises(ValueError):
                    pkg.verify_before_delivery(directory, pin, dict(self.batch, split=self.other))
            self.binding.update(generation=i+1, session=f"fixture-{i}")
            binding = dict(instance_id="n", generation=i+1, session=f"fixture-{i}",
                           deadline=self.binding["expires"]+120)
            claim = registry.delivery(self.batch, plan, pin, binding, reserve=True)
            permit = cuda.run(*self.args)["permit"]
            fixture.simulated.CudaTest.simulate(self)
            session = ImportSession(self.store, directory, permit, self.confirm)
            ref = session.ingest(self.path)
            with self.assertRaisesRegex(ValueError, "unverified"):
                CandidateExecutor(self.store, remote_snapshot=ref, **adapter.resources(directory))
            summary = dict(success=True, stopped=True, billing_verified=True, plan_sha256=pin,
                           remote_snapshot=ref, approval=self.confirm, stages=len(session.pins),
                           repeat=session.repeat, journal_sha256=session.journal_sha256, registry_sha256=claim)
            path = self.base/f"summary{i}"
            registry.append(path, summary)
            args = self.batch, directory, pin, path, registry.digest(summary)
            if i == 0:
                other = dict(self.batch, batch=dict(self.batch["batch"], index=1))
                with self.assertRaisesRegex(ValueError, "order"):
                    registry.delivery(other, dict(plan, batch=other["batch"]), "a"*64, {}, reserve=True)
                with patch("audit.remote_cuda.repeat_digest", return_value={}):
                    with self.assertRaisesRegex(ValueError, "parity"):
                        registry.accept(*args)
            request["registry_sha256"] = registry.accept(*args)
            with self.assertRaisesRegex(ValueError, "next"):
                registry.accept(*args)
            request["portions"].append(dict(directory=str(directory), store=str(self.store.root),
                                            plan_sha256=pin, ref=ref, approval=self.confirm))
        count = len(self.calls)
        report, agent, ledger = adapter.replay(request, self.base)
        self.assertEqual(len(self.calls), count)
        self.assertEqual(agent, {"suppressed":True})
        self.assertIsNone(ledger)
        self.assertEqual(set(report["profiles"]), set(adapter.NAMES))
        self.assertEqual(report["profiles"]["A"]["all"]["matches"], 5)
        self.assertFalse(any(report["model_calls"].values()))
        merged = report["remote_snapshot"]
        pins = snapshot(self.store, merged, verify=True)
        self.assertEqual(pins["frames"], [f["image_sha256"] for f in self.search["frames"]])
        executor = CandidateExecutor(self.store, remote_snapshot=merged, **adapter.resources(directory))
        self.manager_replay(merged, plan["profiles"]["E"], executor._local_pin)
        for invalid in (dict(request, local_sha256="b"*64), dict(request, registry_sha256="c"*64)):
            with self.assertRaises(ValueError):
                adapter.replay(invalid, self.base)
        with patch.object(optimizer_data, "assert_search_open", side_effect=ValueError("sealed")):
            with self.assertRaisesRegex(ValueError, "sealed"):
                adapter.replay(request, self.base)
        (self.base/"H-local.json").write_bytes(b"[]")
        with self.assertRaises(ValueError):
            adapter.profiles(self.job, self.base)
        self.store.blob_path(next(iter(pins["stages"].values()))).unlink()
        with self.assertRaises((ValueError, OSError)):
            snapshot(self.store, merged, verify=True)

    def test_exact_cover_101(self):
        data = dict(frames=[{}]*101)
        request = dict(campaign_sha256="a"*64, portions=[])
        plans = {}
        for index in range(13):
            pin = sha(str(index).encode())
            request["portions"].append(dict(directory=str(index), ref=pin, approval=pin, plan_sha256=pin))
            plans[pin] = dict(batch=dict(total=101, width=8, index=index, attempt=1), campaign="a"*64)
        with patch.object(adapter, "read", side_effect=lambda path,pin: plans[pin]), \
                patch.object(pkg, "operation", return_value=pkg.COHORT_OPERATION), \
                patch.object(pkg, "campaign", side_effect=lambda p:p["campaign"]):
            self.assertEqual(len(list(adapter.receipts(request, data))[-1][-1]), 5)
            rows = request["portions"]
            for invalid in (rows[:-1], rows[1:], rows[:5]+rows[6:], rows+[rows[-1]], rows[::-1]):
                with self.assertRaises(ValueError):
                    list(adapter.receipts(dict(request, portions=invalid), data))
            plans[pin]["campaign"] = "b"*64
            with self.assertRaises(ValueError):
                list(adapter.receipts(request, data))

    def test_categories_and_rounding(self):
        cats = dict(x="general", y="character")
        for wrong in (dict(general={"y":1}, character={}), dict(general={}, character={"x":1}),
                      dict(general=["x"], character={})):
            with self.assertRaises(ValueError):
                adapter.general_tags(wrong, cats)
        self.assertEqual(adapter.micros(adapter.seconds(.0000005)), 1)
        with self.assertRaises(ValueError):
            adapter.zero(dict(complete=True, issues=[], costs=dict(model_calls=dict(
                dict.fromkeys(adapter.scorer.CALLS, 0), wd_inference=1))))
        with self.assertRaises(ValueError):
            adapter.signature(dict(complete=True, issues=[], regions={"face":[]},
                                   geometry=dict(yolo=[dict(name="face")], sam=[])),
                              dict(detectors=[dict(name="person", enabled=True)]), {})
