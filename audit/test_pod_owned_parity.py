"""Synthetic V2 exports and Manager receipts. No server, provider or real weights."""

import hashlib
import math
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from unittest.mock import patch

from audit import test_pod_v2_native_parity as synthetic
from audit.pod_owned_parity import ENGINES, Import, Run, _decision_groups, compare, freeze
from manager.optimizer_contract import digest as content_hash
from manager.optimizer_planner import policy_options
from manager.pod_archive import _file_pin, _load, _receipts, _save
from manager.pod_client import Denied
from Scripts.artifact_store import computation_key
from Scripts.optimizer_parity import frame_signature
from wdv3_server.archive_stream import V2, PodRecords, Writer
from wdv3_server.archive_semantics import caption
from wdv3_server.contract import digest
from wdv3_server.inference import Inference
from wdv3_server.manifest import MIB, RESERVE


class OwnedParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = synthetic.NativeParityV2()
        cls.addClassCleanup(fixture.doClassCleanups)
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        cls.fixture = fixture
        f = fixture.fixture
        cls.vocabulary = f.root / "wd" / "selected_tags.csv"
        f.profile["tagger"].update(
            weights_sha256=hashlib.sha256(b"fixture").hexdigest(),
            labels_sha256=fixture.plan.vocabulary_sha256,
        )
        # Exercise the streaming Manager's manual-prefix checks.
        f.profile["full"]["add_tags"] = ["prefix_extra"]
        for detector in f.profile["detectors"]:
            detector["model_sha256"] = hashlib.sha256(detector["name"].encode()).hexdigest()
            if detector["name"] == "person":
                detector["rules"] = {
                    "add_tags_to_region": {"manual_extra": 0.55, "blocked_extra": 0.45},
                    "remove_tags_from_region": ["blocked_extra"],
                }
        engines = {}
        for name in ENGINES:
            try:
                engines[name] = version(name)
            except PackageNotFoundError:
                engines[name] = None
        fixture.plan = replace(fixture.plan, profiles_sha256=digest([f.profile]))
        spec = Inference(fixture.plan, fixture.entries, (f.profile,))
        cls.local = Run(spec, "cuda", "1" * 32, engines)
        entries = tuple(replace(e, ref=str(i) * 32) for i, e in enumerate(spec.entries, 3))
        plan = replace(spec.plan, session_id="b" * 32, inputs=tuple(e.commitment for e in entries))
        cls.remote = Run(replace(spec, plan=plan, entries=entries), "cuda", "2" * 32, engines.copy())
        cls.pins = freeze(cls.local, cls.remote, atol=1e-4)
        _, _, cls.rows, cls.tail = fixture.produce(False)

    def setUp(self):
        self.left = self.write(self.local)
        self.right = self.write(self.remote)

    def write(self, run, mutate=None, *, rebind=False):
        spec = run.spec
        plan = spec.plan
        path = self.fixture.fixture.root / plan.sha256
        path.mkdir(exist_ok=True)
        archive = path / "archive.jsonl"
        with archive.open("w", encoding="utf-8", newline="\n") as out:
            writer = Writer(out, limit=1024)
            writer.section("header", dict(schema=V2, **asdict(spec)))
            for index, row in enumerate(deepcopy(self.rows)):
                row["identity"]["ref"] = spec.entries[index].ref
                if rebind:
                    self.rebind_models(row, run)
                if mutate and index == 1:
                    mutate(row)
                row["parity"] = frame_signature(row["result"])
                writer.row(row)
            writer.section("end", dict(self.tail, end=plan.sha256))
        link = {
            "schema": V2,
            "archive": plan.sha256,
            "size": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }
        receipt = _receipts(
            path,
            spec,
            self.fixture.labels,
            None,
            lambda: None,
            self.fixture.admit,
            digest(run.journal),
            link,
            None,
            _file_pin(archive.lstat()),
        )
        receipt.update(
            job=digest(plan.sha256)[:32], plan=plan.sha256, journal=run.journal, reserved_cost=1, traffic=1234
        )
        _save(path / "receipt.json", receipt)
        return Import(path, digest(receipt), receipt["job"])

    @staticmethod
    def rebind_models(row, run):
        """Synthetic device transition: rebuild the complete stage dependency graph."""
        (frame,) = row["raw"]["frames"]
        result = row["result"]
        wd = row["raw"]["model"]["identity"]
        detectors = {s["name"]: s["model_identity"] for s in frame["geometry"]["yolo"]}
        for identity in (wd, *detectors.values()):
            identity.update(compute={"device": run.device}, engines=run.engines)
        result["model"] = deepcopy(row["raw"]["model"])
        result["geometry"] = deepcopy(frame["geometry"])
        parents = {}
        for stage in sorted(row["stages"], key=lambda s: s["stage"] == "wd_crop"):
            kind = stage["stage"]
            model = wd
            if kind == "yolo_geometry":
                name = stage["source"]
                model = detectors[name]
                payload = {
                    "regions": [
                        {k: region[k] for k in ("region_id", "class_id", "confidence", "bbox")}
                        for region in frame["detectors"][name]
                    ]
                }
            elif kind == "wd_full":
                payload = result["full_image"]["raw_scores"]
            else:
                for parent in stage["parents"]:
                    name, parent["geometry"] = parents[parent["geometry"]]
                    payload = result["detectors"][name][parent["region"]]["raw_scores"]
            key = computation_key(kind, {"inputs": stage["inputs"], "dependencies": [], "model": model})
            if kind == "yolo_geometry":
                parents[stage["computation_key"]] = stage["source"], key
            stage["computation_key"] = key
            stage["artifact_id"] = content_hash(
                {
                    "schema_version": 1,
                    "computation_key": key,
                    "stage": kind,
                    **stage["publication"],
                    "dependencies": [],
                    "blobs": {},
                    "payload": payload,
                }
            )

    def check(self, pins=None):
        return compare(
            pins or self.pins,
            self.local,
            self.remote,
            local_import=self.left,
            remote_import=self.right,
            vocabulary=self.vocabulary,
        )

    def test_streams_distinct_refs_and_reports_unknown_separately(self):
        self.left = replace(self.left, manager_seconds=0)
        self.right = replace(self.right, server_seconds=1.5)
        with patch.object(PodRecords, "records", side_effect=AssertionError):
            report = self.check()
        self.assertEqual((report["frames"], report["probabilities"], report["max_abs_error"]), (2, 24, 0))
        self.assertEqual(report["local"]["manager"], {"seconds": 0, "traffic_bytes": 1234})
        self.assertIsNone(report["local"]["server"]["seconds"])
        self.assertIsNone(report["remote"]["manager"]["seconds"])
        self.assertEqual(report["remote"]["server"]["seconds"], 1.5)
        self.assertEqual(report["remote"]["server"]["counters"]["wd_inference"], 6)

    def test_tolerance_and_run_pins(self):
        for bad in (None, True, "0", -1e-8, math.inf, math.nan, math.nextafter(1e-4, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                freeze(self.local, self.remote, atol=bad)
        cpu = replace(self.local, device="cpu"), replace(self.remote, device="cpu")
        self.assertEqual(freeze(*cpu).atol, 0)
        with self.assertRaises(ValueError):
            freeze(self.local, self.local, atol=0)
        with self.assertRaises(ValueError):
            freeze(self.local, replace(self.remote, journal=self.local.journal), atol=0)
        with self.assertRaises(ValueError):
            self.check(replace(self.pins, atol=0))
        with self.assertRaises(ValueError):
            self.check(freeze(*cpu))
        self.remote = replace(self.remote, device="cpu")
        with self.assertRaises(ValueError):
            self.check()
        with self.assertRaisesRegex(ValueError, "frame 0"):
            self.check(freeze(self.local, self.remote, atol=0))

    def test_unpinned_model_and_changed_input_or_version(self):
        spec = self.remote.spec
        profile = deepcopy(spec.profiles[0])
        del profile["detectors"][0]["model_sha256"]
        missing = replace(
            spec, profiles=(profile,), plan=replace(spec.plan, profiles_sha256=digest([profile]))
        )
        with self.assertRaises(ValueError):
            freeze(replace(self.local, spec=missing), self.remote, atol=0)
        entries = spec.entries[::-1]
        changed = replace(
            spec, entries=entries, plan=replace(spec.plan, inputs=tuple(e.commitment for e in entries))
        )
        with self.assertRaises(ValueError):
            freeze(self.local, replace(self.remote, spec=changed), atol=0)
        self.remote = replace(
            self.remote, spec=replace(spec, plan=replace(spec.plan, versions_sha256="7" * 64))
        )
        with self.assertRaises(ValueError):
            self.check()

    def test_synthetic_cpu_cuda_and_explicit_engine_difference(self):
        spec = self.local.spec
        self.local = replace(
            self.local, device="cpu", engines=dict(self.local.engines, torch="synthetic-cpu"),
            spec=replace(spec, plan=replace(spec.plan, versions_sha256="8" * 64)),
        )
        with self.assertRaises(ValueError):
            freeze(self.local, self.remote, atol=0)
        pins = freeze(self.local, self.remote, atol=0, engine_differences=("torch",))
        self.left = self.write(self.local, rebind=True)
        self.assertEqual(self.check(pins)["max_abs_error"], 0)
        self.local = replace(self.local, engines=dict(self.local.engines, torch="substituted"))
        with self.assertRaises(ValueError):
            self.check(pins)
        with self.assertRaisesRegex(ValueError, "frame 0"):
            self.check(freeze(self.local, self.remote, atol=0, engine_differences=("torch",)))

    def test_memory_admission_before_dictionary_and_manual_sets(self):
        with patch("audit.pod_owned_parity.LowRamMonitor") as monitor:
            probe = monitor.return_value.preflight
            probe.return_value = {"available_bytes": RESERVE + MIB - 1}
            with patch("audit.pod_owned_parity.dictionary") as load, self.assertRaises(ValueError):
                self.check()
            load.assert_not_called()
            probe.return_value = {"available_bytes": RESERVE + MIB}
            with patch("audit.pod_owned_parity._receipts") as validate, self.assertRaises(ValueError):
                self.check()
            validate.assert_not_called()

    def test_manual_scores_including_rejected_out_of_vocabulary(self):
        def drift(tag):
            def mutate(row):
                result = row["result"]
                decision = result["detectors"]["person"][0]["decisions"]["general"][tag]
                if tag == "blocked_extra":
                    self.assertNotIn("assigned_score", decision)
                    self.assertEqual(decision["status"], "rejected")
                decision["score"] += 1e-6
                for item in result["decisions"]:
                    if item["source"] == "person" and item["tag"] == tag:
                        item["score"] = decision["score"]
                if tag == "manual_extra":
                    result["detectors"]["person"][0]["general"][tag] = decision["score"]
                    result["merged_tags"]["general"][tag] = decision["score"]
            return mutate

        self.right = self.write(self.remote, drift("blocked_extra"))
        with self.assertRaisesRegex(ValueError, "frame 1"):
            self.check()
        for tag in ("blocked_extra", "manual_extra"):
            with self.subTest(tag=tag):
                self.left = self.write(self.local, drift(tag))
                self.right = self.write(self.remote, drift(tag))
                with self.assertRaisesRegex(ValueError, "frame 1"):
                    self.check()

    def test_manual_additions_can_change_order_between_processes(self):
        def reverse_additions(row):
            result = row["result"]
            decisions = result["detectors"]["person"][0]["decisions"]
            local = decisions["general"]
            tags = {"manual_extra", "blocked_extra"}
            ordered = list(local)
            i, j = [n for n, tag in enumerate(ordered) if tag in tags]
            ordered[i], ordered[j] = ordered[j], ordered[i]
            decisions["general"] = {tag: local[tag] for tag in ordered}
            # Each archive must still match its own local emission order.
            items = result["decisions"]
            i, j = [n for n, item in enumerate(items) if item["tag"] in tags]
            items[i], items[j] = items[j], items[i]

        self.right = self.write(self.remote, reverse_additions)
        self.assertEqual(self.check()["max_abs_error"], 0)

    def test_duplicate_global_decision_is_not_collapsed_by_semantic_key(self):
        for tag in ("blocked_extra", "prefix_extra"):
            result = deepcopy(self.rows[1]["result"])
            items = result["decisions"]
            index = next(i for i, item in enumerate(items) if item["tag"] == tag)
            items.insert(index, deepcopy(items[index]))
            reader = SimpleNamespace(decisions=items.__iter__)
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                list(_decision_groups(reader, result, self.fixture.labels["character"]))

    @staticmethod
    def remove_prefix_tag(row):
        merged = row["result"]["merged_tags"]
        del merged["general"]["prefix_extra"]
        del merged["provenance"]["prefix_extra"]
        merged["caption"] = ", ".join(sorted(merged["general"].keys() | merged["character"].keys()))
        merged["taglist"] = merged["caption"].replace("_", " ")
        row["caption"] = caption(merged)

    @staticmethod
    def omit_manual(row):
        items = row["result"]["decisions"]
        (manual,) = [item for item in items if item["source"] == "manual_rule"]
        items.remove(manual)

    def assert_missing_tail_denied(self, mutate):
        for run in (self.local, self.remote):
            with self.subTest(journal=run.journal), self.assertRaises(Denied):
                self.write(run, mutate)

        # write() left both malformed streams on disk. Pin those bytes for
        # compare's independent frame pass; Manager refused to issue receipts.
        def pin_stream(run, saved, labels, memory):
            archive = saved.directory / "archive.jsonl"
            return _file_pin(archive.lstat()), _load(saved.directory / "receipt.json")

        with patch("audit.pod_owned_parity._validate", side_effect=pin_stream):
            with self.assertRaisesRegex(ValueError, "frame 1"):
                self.check()

    def test_both_omit_prefix_with_merged_tag_and_provenance(self):
        def omit(row):
            self.omit_manual(row)
            self.remove_prefix_tag(row)

        self.assert_missing_tail_denied(omit)

    def test_both_omit_entire_rejected_prefix_tail(self):
        profile = deepcopy(self.local.spec.profiles[0])
        profile["full"]["remove_tags"] = ["prefix_extra"]

        def repin(run):
            plan = replace(run.spec.plan, profiles_sha256=digest([profile]))
            return replace(run, spec=replace(run.spec, profiles=(profile,), plan=plan))

        self.local, self.remote = repin(self.local), repin(self.remote)
        self.pins = freeze(self.local, self.remote, atol=1e-4)
        self.rows = deepcopy(self.rows)
        for row in self.rows:
            self.remove_prefix_tag(row)
            result = row["result"]
            result["settings"]["options"] = policy_options(profile)
            (manual,) = [item for item in result["decisions"] if item["source"] == "manual_rule"]
            manual.update(status="rejected", reason="global_remove")
        self.left = self.write(self.local)
        self.right = self.write(self.remote)
        self.assertEqual(self.check()["max_abs_error"], 0)
        self.assert_missing_tail_denied(self.omit_manual)

    def test_identical_bad_metadata_or_merged_copies(self):
        def fake_score(row):
            merged = row["result"]["merged_tags"]
            merged["general"]["bow"] = 0.81
            merged["provenance"]["bow"]["model_score"] = 0.81
            # Keep each archive's global decision reasons internally valid.
            for item in row["result"]["decisions"]:
                if item["tag"] == "bow" and item["status"] == "accepted":
                    item["reason"] = "lower_score"

        for mutate in (
            fake_score,
            lambda row: row["result"]["merged_tags"]["provenance"]["bow"].update(source="full"),
            lambda row: row["result"]["merged_tags"]["provenance"]["manual_extra"].update(
                region_source="face:0"
            ),
            lambda row: row["result"]["detectors"]["person"][0]["provenance"]["manual_extra"].update(
                assigned_score=0.550001
            ),
            lambda row: row["result"].update(schema_version=True),
            lambda row: row["result"]["settings"].update(sam_model="unexpected"),
            lambda row: row["result"]["settings"].update(postprocessing=["unexpected"]),
        ):
            with self.subTest(mutate=mutate):
                self.left = self.write(self.local, mutate)
                self.right = self.write(self.remote, mutate)
                with self.assertRaisesRegex(ValueError, "frame 1"):
                    self.check()

    @staticmethod
    def change_low(value):
        """Vary a rejected crop probability, rebuilding all dependent hashes."""
        def mutate(row):
            raw = row["raw"]["frames"][0]["detectors"]["person"][0]
            result = row["result"]["detectors"]["person"][0]
            raw["general"]["low"] = result["raw_scores"]["general"]["low"] = value
            result["decisions"]["general"]["low"]["score"] = value
            for item in row["result"]["decisions"]:
                if item["source"] == "person" and item["tag"] == "low":
                    item["score"] = value
            (crop,) = [
                s
                for s in row["stages"]
                if s["stage"] == "wd_crop" and s["inputs"]["crop_policy"] == raw["view"]["fingerprint"]
            ]
            crop["artifact_id"] = content_hash(
                dict(
                    schema_version=1,
                    computation_key=crop["computation_key"],
                    stage="wd_crop",
                    **crop["publication"],
                    dependencies=[],
                    blobs={},
                    payload=result["raw_scores"],
                )
            )

        return mutate

    def test_inclusive_absolute_boundary_on_rejected_crop(self):
        self.left = self.write(self.local, self.change_low(0.0))
        self.right = self.write(self.remote, self.change_low(1e-4))
        self.assertEqual(self.check()["max_abs_error"], 1e-4)
        with self.assertRaisesRegex(ValueError, "frame 1"):
            self.check(freeze(self.local, self.remote, atol=0))
        self.right = self.write(self.remote, self.change_low(math.nextafter(1e-4, 1)))
        with self.assertRaisesRegex(ValueError, "frame 1"):
            self.check()

    def test_valid_but_different_pixels_crop_tags_and_reasons(self):
        def reason(row):
            row["result"]["full_image"]["decisions"]["general"]["low"]["reason"] = "different"
            for item in row["result"]["decisions"]:
                if item["source"] == "full" and item["tag"] == "low":
                    item["reason"] = "different"

        def crop(row):
            stage = next(s for s in row["stages"] if s["stage"] == "wd_crop")
            stage["inputs"]["pixels"] = "0" * 64
            stage["computation_key"] = computation_key(
                "wd_crop",
                {"inputs": stage["inputs"], "dependencies": [], "model": row["raw"]["model"]["identity"]},
            )
            record = next(
                r
                for rows in row["result"]["detectors"].values()
                for r in rows
                if r["view"]["fingerprint"] == stage["inputs"]["crop_policy"]
            )
            stage["artifact_id"] = content_hash(
                dict(
                    schema_version=1,
                    computation_key=stage["computation_key"],
                    stage="wd_crop",
                    **stage["publication"],
                    dependencies=[],
                    blobs={},
                    payload=record["raw_scores"],
                )
            )

        for mutate in (
            reason,
            crop,
            lambda row: row["identity"].update(pixel_sha256="0" * 64),
            lambda row: row["result"]["full_image"]["general"].update(bow=0.4),
        ):
            with self.subTest(mutate=mutate):
                self.right = self.write(self.remote, mutate)
                with self.assertRaisesRegex(ValueError, "frame 1"):
                    self.check()

    def test_both_sides_missing_filtered_ratings(self):
        def missing(row):
            row["result"]["detectors"]["face"][0]["ratings"].clear()

        self.left = self.write(self.local, missing)
        self.right = self.write(self.remote, missing)
        with self.assertRaisesRegex(ValueError, "frame 1"):
            self.check()

    def test_receipt_chain_and_import_binding(self):
        path = self.right.directory / "receipt.json"
        original = _load(path)
        for key, value in (
            ("journal", self.local.journal),
            ("job", "9" * 32),
            ("ranges", []),
            ("status", "partial"),
            ("head", "0" * 64),
            ("traffic", True),
        ):
            with self.subTest(key=key):
                changed = dict(original, **{key: value})
                _save(path, changed)
                self.right = replace(self.right, receipt_sha256=digest(changed))
                with self.assertRaises(ValueError):
                    self.check()
        _save(path, original)
        with self.assertRaises(ValueError):
            self.check()

    def test_incomplete_stream_and_invalid_measurements(self):
        saved = self.right
        for bad in (-1, True, math.nan, math.inf):
            self.right = replace(saved, server_seconds=bad)
            with self.assertRaises(ValueError):
                self.check()
        self.right = saved
        archive = saved.directory / "archive.jsonl"
        # Even with a new link and ledger digest a truncated tail cannot pass.
        data = archive.read_bytes()[:-10]
        archive.write_bytes(data)
        marker = saved.directory / "receipt.json"
        receipt = _load(marker)
        receipt["link"].update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        _save(marker, receipt)
        self.right = replace(saved, receipt_sha256=digest(receipt))
        with self.assertRaises((ValueError, Denied)):
            self.check()
