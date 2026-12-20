"""Writer -> Manager validate -> replay, on one synthetic archive.

The archive is produced by the real ``wdv3_server.inference`` writer
through the stock light fixtures (mocked model forwards, fake weights
files, no torch, no downloads).  Those same bytes then go through the
Manager metadata admission (``manager.pod_archive_check.validate``)
and the independent pod replay (``wdv3_server.replay``) with the
original image file already deleted and model hooks forbidden from
firing again.  The v2 seam uses the real trusted adapter
``wdv3_server.archive_stream.PodRecords``; a writer failure fails the
run, it is never skipped away.

The single producer profile below is a *simplified plumbing fixture*
(both detectors on, invented thresholds .6/.7).  It only stands in for
a single-source archive.  The real cohort variants A/C/E/G-fast/G/H are
operator-pinned definitions built by
``audit.cohort_search_replay.profiles(base, configs)`` and committed by
the ``DEFINITIONS`` hash there; nothing in this file may be read as
those profiles, and operator config files are not read here.
"""
import builtins
import hashlib
import io
import json
import os
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from wdv3_server.archive_stream import V2, PodRecords
from wdv3_server.contract import Plan, PROTOCOL, digest
from wdv3_server.inference import Inference, inference_adapter, version_pin
from wdv3_server.manifest import LIMITS, Memory, Original
from wdv3_server.test_replay import _ImportGuard
from wdv3_server.replay import ReplayError, dictionary as replay_dictionary
from wdv3_server.replay import replay, verify

LABELS_CSV = b"name,category\nbow,0\nlow,0\nhero,4\nsafe,9\n"
RESERVE = 768 * 1024 * 1024


class PodReplayIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            # No retries: without the 768 MiB reserve the run is skipped,
            # never weakened.
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None
        cls.guard = _ImportGuard()
        cls.enterClassContext(patch.object(builtins, "__import__", cls.guard))
        cls.enterClassContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging":
                SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model":
                SimpleNamespace(load_yolo_model=None),
            "torch": None,
        }))
        from PIL import Image
        from Scripts import optimizer_executor

        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        wd = cls.root / "wd"
        wd.mkdir()
        (wd / "model.safetensors").write_bytes(b"fixture")
        labels_path = wd / "selected_tags.csv"
        labels_path.write_bytes(LABELS_CSV)
        cls.settings = dict(device="cuda", wd_models={"vit": wd},
                            yolo_models={})
        detectors = []
        for name in ("person", "face"):
            path = cls.root / (name + ".pt")
            path.write_text(name)
            cls.settings["yolo_models"][path.name] = path
            detectors.append(dict(name=name, model_path=path.name,
                                  classes=[0], kind="yolo", confidence=.3))
        # Simplified single-source fixture profile (E-like shape only;
        # thresholds are plumbing values, NOT the pinned cohort E).
        cls.profile = dict(schema_version=1, name="single-source-synthetic",
                           tagger=dict(model="vit"), detectors=detectors,
                           full=dict(gen_threshold=.6, char_threshold=.7))
        cls.enterClassContext(patch.object(
            optimizer_executor, "_preflight_wd", return_value=(
                dict(model_id="vit", local_path=str(wd),
                     compute=dict(device="cuda"),
                     files={"weights": str(wd / "model.safetensors"),
                            "selected_tags.csv": str(labels_path)}),
                dict(general={"bow", "low"}, character={"hero"},
                     ratings={"safe"}))))
        cls.hooks = dict(
            wd=Mock(side_effect=lambda images: [
                dict(general=dict(bow=.8 if im.width < 10 else .4, low=.01),
                     character=dict(hero=.75), ratings=dict(safe=.94))
                for im in images]),
            yolo=Mock(side_effect=lambda im, src: dict(regions=[dict(
                bbox=[int(src["name"] == "face"), 1, 8, 8], class_id=0,
                confidence=.92)])))
        first_path = cls.root / "image-one.png"
        with Image.new("RGBA", (10, 10), "green") as im:
            im.paste("black", (0, 0, 4, 4))
            im.save(first_path)
        second_path = cls.root / "image-two.png"
        with Image.new("RGBA", (12, 8), "blue") as im:
            im.paste("white", (2, 2, 10, 6))
            im.save(second_path)
        cls.blobs = {ref: path.read_bytes() for ref, path in
                     (("1" * 32, first_path), ("2" * 32, second_path))}
        cls.workspace = Memory(1000, 1000)
        cls.free = Memory(2 << 30, 2 << 30)
        cls.entries = tuple(
            Original(ref, hashlib.sha256(blob).hexdigest(), len(blob),
                     "png", width, height)
            for ref, blob, (width, height) in (
                ("1" * 32, cls.blobs["1" * 32], (10, 10)),
                ("2" * 32, cls.blobs["2" * 32], (12, 8))))
        cls.plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                        tuple(e.commitment for e in cls.entries), (2,),
                        digest([cls.profile]), LIMITS,
                        version_pin(cls.settings, cls.workspace),
                        hashlib.sha256(LABELS_CSV).hexdigest())
        cls.spec = Inference(cls.plan, cls.entries, (cls.profile,))
        cls.events = []
        execute, accept = inference_adapter(
            cls.spec, settings=cls.settings, workspace=cls.workspace,
            available=lambda: cls.free,
            upload=lambda ref: io.BytesIO(cls.blobs[ref]),
            directory=cls.root / "archive-v1", hooks=cls.hooks,
            event=cls.events.append)
        cls.link1 = accept(cls.plan, execute(cls.plan, lambda _n: None,
                                             lambda: False))
        cls.archive1 = (cls.root / "archive-v1"
                        / (cls.plan.sha256 + ".jsonl")).read_bytes()
        cls.rows1 = [json.loads(line)
                     for line in cls.archive1.decode().splitlines()]
        # Replay below must need no originals: the source files are gone.
        first_path.unlink()
        second_path.unlink()
        # Full multi-frame v2 seam: the trusted adapter now aggregates its
        # tail tallies across frames (archive_stream records() keeps one
        # tallies list over the whole entry loop), so the two-frame
        # writer -> Manager validate -> PodRecords -> replay chain runs
        # end to end and a tail holding the last frame's tally instead of
        # the sum is refused everywhere.
        cls.plan_v2 = replace(
            cls.plan,
            versions_sha256=version_pin(cls.settings, cls.workspace,
                                        schema=V2))
        cls.spec_v2 = Inference(cls.plan_v2, cls.entries, (cls.profile,))
        execute2, accept2 = inference_adapter(
            cls.spec_v2, settings=cls.settings, workspace=cls.workspace,
            available=lambda: cls.free,
            upload=lambda ref: io.BytesIO(cls.blobs[ref]),
            directory=cls.root / "archive-v2", hooks=cls.hooks,
            event=lambda _row: None, schema=V2)
        cls.link2 = accept2(cls.plan_v2, execute2(cls.plan_v2,
                                                  lambda _n: None,
                                                  lambda: False))
        cls.archive2_path = (cls.root / "archive-v2"
                             / (cls.plan_v2.sha256 + ".jsonl"))
        cls.archive2 = cls.archive2_path.read_bytes()
        cls.calls_after_production = {k: v.call_count
                                      for k, v in cls.hooks.items()}
        cls.labels_manager = None
        cls.labels_replay = replay_dictionary(
            labels_path, cls.plan.vocabulary_sha256)

    def manager_labels(self):
        if self.labels_manager is None:
            from manager.pod_archive_check import dictionary

            self.labels_manager = dictionary(
                self.root / "wd" / "selected_tags.csv",
                self.plan.vocabulary_sha256)
        return self.labels_manager

    @staticmethod
    def receipt(plan, link, schema):
        return dict(schema=schema, archive=plan.sha256,
                    sha256=link["sha256"], size=link["size"])

    def v2_source(self):
        peaks = []

        def admit(size):
            peaks.append(size)
            if size > RESERVE:
                raise MemoryError("restore estimate exceeds the reserve")

        source = PodRecords(self.archive2_path, self.spec_v2,
                            self.link2["sha256"], self.link2["size"], admit)
        return source, peaks

    def assert_no_model_calls(self):
        self.assertEqual({k: v.call_count for k, v in self.hooks.items()},
                         self.calls_after_production)
        self.assertEqual(self.guard.attempts, [])

    def test_writer_v1_manager_validate_then_replay(self):
        from manager.pod_archive_check import validate

        ranges = list(validate(io.BytesIO(self.archive1), self.spec,
                               self.manager_labels(), lambda _n: None))
        self.assertEqual([(r["start"], r["end"]) for r in ranges], [(0, 2)])
        self.assert_no_model_calls()

        summary = verify(io.BytesIO(self.archive1), self.plan, self.entries,
                         (self.profile,), self.labels_replay,
                         receipt=self.receipt(self.plan, self.link1, "pod-inference-jsonl-v1"))
        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["model_calls"], 0)
        results = list(replay(io.BytesIO(self.archive1), self.plan,
                              self.entries, (self.profile,),
                              self.labels_replay,
                              receipt=self.receipt(self.plan, self.link1, "pod-inference-jsonl-v1")))
        self.assertEqual([r["caption"] for r in results],
                         [row["caption"] for row in self.rows1[1:3]])
        self.assertEqual([r["parity"] for r in results],
                         [row["parity"] for row in self.rows1[1:3]])
        self.assertTrue(all(r["model_calls"] == 0 for r in results))
        self.assert_no_model_calls()

    def test_policy_variant_from_single_source(self):
        receipt = self.receipt(self.plan, self.link1, "pod-inference-jsonl-v1")
        variant = deepcopy(self.profile)
        variant["full"] = dict(gen_threshold=.1, char_threshold=.5)
        results = list(replay(io.BytesIO(self.archive1), self.plan,
                              self.entries, (self.profile,),
                              self.labels_replay, targets=[variant],
                              receipt=receipt))
        self.assertEqual(len(results), 2)
        archived_parity = [row["parity"] for row in self.rows1[1:3]]
        self.assertTrue(all(r["parity"] != p for r, p in
                            zip(results, archived_parity)))
        # Policy replay binds the rules it actually applies.
        for row in results:
            self.assertEqual(row["result"]["source_settings"],
                             row["result"]["settings"]["sources"])
        self.assert_no_model_calls()

    def test_producer_weights_and_counters_match_stages(self):
        from manager.optimizer_contract import digest as content_hash
        from manager.pod_archive_check import validate
        from manager.pod_client import Denied

        # The real producer archives resolved identities with the derived
        # weights hash (Scripts.inference_plan.model_identity); replay and
        # the Manager admission both verify it.
        for row in self.rows1[1:3]:
            wd = row["raw"]["model"]["identity"]
            weights = {name: value for name, value in wd["files"].items()
                       if "weight" in name}
            self.assertIn("weights", weights)
            self.assertEqual(wd["weights_sha256"], content_hash(weights))
            for geometry in row["raw"]["frames"][0]["geometry"]["yolo"]:
                detector = geometry["model_identity"]
                det_weights = {name: value
                               for name, value in detector["files"].items()
                               if "weight" in name}
                self.assertEqual(detector["weights_sha256"],
                                 content_hash(det_weights))
        # Producer counters bind to the computed stages, exactly the way
        # the replay reconciliation (and Manager) re-derives them.  Two
        # frames, both detectors on, hooks used (no load accounting).
        computed_wd = computed_yolo = 0
        for row in self.rows1[1:3]:
            for stage in row["stages"]:
                if stage["stage"] in ("wd_full", "wd_crop"):
                    computed_wd += stage["status"] == "computed"
                elif stage["stage"] == "yolo_geometry":
                    computed_yolo += stage["status"] == "computed"
        counters = self.rows1[-1]["counters"][0]
        self.assertEqual(counters, {"wd_load": 0, "wd_inference": computed_wd,
                                    "yolo_load": 0,
                                    "yolo_inference": computed_yolo,
                                    "sam_inference": 0})
        self.assertEqual((computed_wd, computed_yolo), (6, 4))

        def corrupt_bytes(lines):
            return b"".join(
                (json.dumps(x, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")) + "\n").encode()
                for x in lines), {"schema": "pod-inference-jsonl-v1",
                                  "archive": self.plan.sha256}
        # Both admissions refuse a producer that misbinds its weights...
        lines = deepcopy(self.rows1)
        lines[1]["raw"]["model"]["identity"]["weights_sha256"] = "0" * 64
        corrupt, partial = corrupt_bytes(lines)
        receipt = dict(partial, sha256=hashlib.sha256(corrupt).hexdigest(),
                       size=len(corrupt))
        with self.assertRaises((ValueError, Denied, KeyError)):
            list(validate(io.BytesIO(corrupt), self.spec,
                          self.manager_labels(), lambda _n: None))
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(corrupt), self.plan, self.entries,
                   (self.profile,), self.labels_replay, receipt=receipt)
        # ...and one that miscounts its own model calls.
        lines = deepcopy(self.rows1)
        lines[-1]["counters"][0]["wd_inference"] += 1
        corrupt, partial = corrupt_bytes(lines)
        receipt = dict(partial, sha256=hashlib.sha256(corrupt).hexdigest(),
                       size=len(corrupt))
        with self.assertRaises((ValueError, Denied, KeyError)):
            list(validate(io.BytesIO(corrupt), self.spec,
                          self.manager_labels(), lambda _n: None))
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(corrupt), self.plan, self.entries,
                   (self.profile,), self.labels_replay, receipt=receipt)
        # Tampering after publication is caught by the external receipt.
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(corrupt), self.plan, self.entries,
                   (self.profile,), self.labels_replay,
                   receipt=self.receipt(self.plan, self.link1, "pod-inference-jsonl-v1"))
        self.assert_no_model_calls()

    def test_v2_writer_archive_manager_validate_and_replay_seam(self):
        from manager.pod_archive_check import validate

        scratch = self.root / "v2-scratch"
        scratch.mkdir(exist_ok=True)
        ranges = list(validate(io.BytesIO(self.archive2), self.spec_v2,
                               self.manager_labels(), lambda _n: None,
                               schema=V2, scratch=scratch))
        self.assertEqual([(r["start"], r["end"]) for r in ranges], [(0, 2)])
        receipt = self.receipt(self.plan_v2, self.link2, V2)
        source, peaks = self.v2_source()
        summary = verify(source, self.plan_v2, self.entries,
                         (self.profile,), self.labels_replay, receipt=receipt)
        self.assertEqual(summary["schema"], V2)
        self.assertEqual(summary["rows"], 2)
        source, _peaks = self.v2_source()
        results = list(replay(source, self.plan_v2, self.entries,
                              (self.profile,), self.labels_replay,
                              receipt=receipt))
        self.assertEqual(len(results), 2)
        # Same deterministic fixture inputs: captions/parity cross formats,
        # frame by frame.
        self.assertEqual([r["caption"] for r in results],
                         [row["caption"] for row in self.rows1[1:3]])
        self.assertEqual([r["parity"] for r in results],
                         [row["parity"] for row in self.rows1[1:3]])
        self.assertTrue(peaks)
        self.assertLessEqual(max(peaks), RESERVE)
        # Aggregated producer counters agree across formats: the tail
        # carries the sum over both frames, not the last frame's tally.
        self.assertEqual(self.rows1[-1]["counters"],
                         json.loads(json.dumps(self.archive2_tail_counters())))
        # The receipt must bind the adapter's own transport pins.
        source, _peaks = self.v2_source()
        with self.assertRaises(ReplayError):
            verify(source, self.plan_v2, self.entries,
                   (self.profile,), self.labels_replay,
                   receipt=dict(receipt, size=receipt["size"] - 1))
        self.assert_no_model_calls()

    def archive2_tail_counters(self):
        """Tail counters of the v2 archive, read through the trusted adapter."""
        rows = list(self.v2_source()[0].records())
        tail = rows[-1]
        self.assertEqual(set(tail), {"end", "counters"})
        return tail["counters"]

    def test_v2_tail_counters_last_frame_instead_of_sum_refused(self):
        """A producer that resets its counters per frame fails admission.

        The tail must aggregate over both frames: the last frame's tally
        (one WD call fewer) is refused by the trusted adapter's tail
        binding, by the Manager admission and by the replay gate, and no
        result series is ever published for it.
        """
        from manager.pod_archive_check import validate
        from manager.pod_client import Denied

        from wdv3_server.archive_stream import LIMIT, Writer

        # Real V2 records from the trusted adapter (real header with the
        # V2 versions pin, real restored frames, real tail) -- never the
        # V1 rows with only the schema label swapped, which would refuse
        # on the plan digest before ever reaching the counters.
        records = list(self.v2_source()[0].records())
        self.assertEqual(records[0]["schema"], V2)
        self.assertEqual(records[-1]["end"], self.plan_v2.sha256)

        def repackage(tail_counters, name):
            stream = io.StringIO()
            writer = Writer(stream, limit=LIMIT)
            writer.section("header", records[0])
            for row in records[1:-1]:
                writer.row(row)
            writer.section("end", dict(records[-1], counters=tail_counters))
            data = stream.getvalue().encode()
            path = self.root / name
            path.write_bytes(data)
            receipt = dict(schema=V2, archive=self.plan_v2.sha256,
                           sha256=hashlib.sha256(data).hexdigest(),
                           size=len(data))
            return path, receipt

        # Positive control: the untouched records repackage to a valid
        # archive under the correctly recomputed external receipt.
        good_path, good_receipt = repackage(records[-1]["counters"],
                                            "archive-v2-repacked.jsonl")
        good = PodRecords(good_path, self.spec_v2, good_receipt["sha256"],
                          good_receipt["size"], lambda size: None)
        self.assertEqual(list(good.records())[-1], records[-1])
        summary = verify(PodRecords(good_path, self.spec_v2,
                                    good_receipt["sha256"],
                                    good_receipt["size"], lambda size: None),
                         self.plan_v2, self.entries, (self.profile,),
                         self.labels_replay, receipt=good_receipt)
        self.assertEqual(summary["rows"], 2)

        # The tail must aggregate over both frames; model it as the
        # producer's per-frame mistake: the last frame's own tally.
        last_frame = dict(wd=0, yolo=0)
        for stage in records[-2]["stages"]:
            if stage.get("status") != "computed":
                continue
            kind = stage.get("stage")
            if kind in ("wd_full", "wd_crop"):
                last_frame["wd"] += 1
            elif kind == "yolo_geometry":
                last_frame["yolo"] += 1
        self.assertNotEqual((last_frame["wd"], last_frame["yolo"]), (0, 0))
        corrupted = [{"wd_load": 0,
                      "wd_inference": last_frame["wd"],
                      "yolo_load": 0,
                      "yolo_inference": last_frame["yolo"],
                      "sam_inference": 0}]
        self.assertNotEqual(corrupted, records[-1]["counters"])
        path, receipt = repackage(corrupted, "archive-v2-lastframe.jsonl")
        # The trusted adapter refuses the tail before yielding anything.
        source = PodRecords(path, self.spec_v2, receipt["sha256"],
                            receipt["size"], lambda size: None)
        with self.assertRaises(ValueError):
            list(source.records())
        (self.root / "v2-tail-scratch").mkdir(exist_ok=True)
        with self.assertRaises((ValueError, Denied, KeyError)):
            list(validate(io.BytesIO(path.read_bytes()), self.spec_v2,
                          self.manager_labels(), lambda _n: None,
                          schema=V2, scratch=self.root / "v2-tail-scratch"))
        with self.assertRaises(ReplayError):
            verify(source, self.plan_v2, self.entries, (self.profile,),
                   self.labels_replay, receipt=receipt)
        self.assert_no_model_calls()

    def test_tail_corruption_refuses_without_series(self):
        from manager.pod_archive_check import validate
        from manager.pod_client import Denied

        lines = [json.loads(line)
                 for line in self.archive1.decode().splitlines()]
        lines[-1] = dict(lines[-1], end="0" * 64)
        corrupt = b"".join(
            (json.dumps(x, ensure_ascii=False, allow_nan=False,
                        separators=(",", ":")) + "\n").encode()
            for x in lines)
        # No summary and no completed series may be published: both the
        # Manager admission and the replay gate refuse the whole archive.
        with self.assertRaises((ValueError, Denied, KeyError)):
            list(validate(io.BytesIO(corrupt), self.spec,
                          self.manager_labels(), lambda _n: None))
        receipt = dict(schema="pod-inference-jsonl-v1", archive=self.plan.sha256,
                       sha256=hashlib.sha256(corrupt).hexdigest(),
                       size=len(corrupt))
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(corrupt), self.plan, self.entries,
                   (self.profile,), self.labels_replay, receipt=receipt)
        with self.assertRaises(ReplayError):
            list(replay(io.BytesIO(corrupt), self.plan, self.entries,
                        (self.profile,), self.labels_replay, receipt=receipt))
        # Bytes that disagree with the published external receipt are
        # refused by the receipt binding itself.
        with self.assertRaises(ReplayError):
            verify(io.BytesIO(corrupt), self.plan, self.entries,
                   (self.profile,), self.labels_replay,
                   receipt=self.receipt(self.plan, self.link1, "pod-inference-jsonl-v1"))
        self.assert_no_model_calls()

    def test_operator_definitions_pinned_not_fixture(self):
        from audit import cohort_search_replay as cohort

        self.assertEqual(cohort.NAMES, ("A", "C", "E", "G-fast", "G", "H"))
        self.assertEqual(len(cohort.DEFINITIONS), 64)
        int(cohort.DEFINITIONS, 16)
        # The fixture profile is simplified plumbing, not a cohort member.
        self.assertNotIn(self.profile["name"], cohort.NAMES)
        self.assertEqual(self.profile["full"],
                         dict(gen_threshold=.6, char_threshold=.7))

    @unittest.skipUnless(
        os.environ.get("WDV3_POD_REPLAY_OPERATOR_CONFIGS"),
        "real pinned A/C/E/G-fast/G/H are checked operator-side only; "
        "no user config files are read by this test")
    def test_operator_pinned_definitions_opt_in(self):
        from audit import cohort_search_replay as cohort
        from manager.optimizer_contract import profile_digest

        configs = Path(os.environ["WDV3_POD_REPLAY_OPERATOR_CONFIGS"])
        base = json.loads((configs / "base.json").read_text(encoding="utf-8"))
        variants = cohort.profiles(base, configs)
        # profiles() returns the pilot A-F parity controls merged with
        # the six researched candidates (A/C/E coincide with the pilot
        # and are equality-checked inside profiles(); G-fast/G/H are
        # added): exactly nine keys. NAMES itself is only the ordered
        # researched six, checked separately below.
        self.assertEqual(set(variants), set("ABCDEF") | {"G-fast", "G", "H"})
        self.assertEqual(tuple(cohort.NAMES),
                         ("A", "C", "E", "G-fast", "G", "H"))
        self.assertEqual(
            len({profile_digest(variants[n]) for n in cohort.NAMES}), 6)


if __name__ == "__main__":
    unittest.main()
