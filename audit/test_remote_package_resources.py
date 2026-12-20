from copy import deepcopy
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audit.remote_package import YOLO, build_package, delivery_profiles, regular, verify_before_delivery
from audit.remote_package_yolo import independent_yolo
from audit.test_remote_import import Fixture
from audit.test_remote_package import fixture
from manager.dot_research_pilot import build_pilot_profiles
from Scripts.optimizer_executor import CandidateExecutor


def original_job(job):
    job = deepcopy(job)
    models = job["settings"]["yolo_models"]
    detectors = job["baseline_profile"]["detectors"]
    for detector in detectors:
        key = detector["name"]
        models[key] = models.pop(detector["model_path"])
        detector["model_path"] = key
    detectors.append(dict(name="accessory_sam", kind="sam", enabled=False, prompt="private-query",
                          confidence=.5, mask_threshold=.5, min_mask_area_px=1, max_regions=2))
    job["bounds"]["detectors"].append("accessory_sam")
    return job


class ProjectionTest(Fixture):
    def test_local_replay_original_profiles(self):
        job = original_job(self.job)
        original = deepcopy(job)
        profiles = build_pilot_profiles(job["baseline_profile"], job["bounds"])
        dest = self.base / "projected"
        pin = build_package(dest, pilot=job)["plan_sha256"]
        self.assertTrue(verify_before_delivery(dest, pin, job))
        self.assertEqual(job, original)
        self.assertEqual((dest / "plan.json").read_bytes(), (self.bundle / "plan.json").read_bytes())
        self.assertNotIn(b"private-query", (dest / "plan.json").read_bytes())
        ref = self.populate()
        self.enterContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None)}))

        def replay(settings, variants):
            worker = CandidateExecutor(self.store, wd_models=settings["wd_models"],
                                       yolo_models=settings["yolo_models"], remote_snapshot=ref)
            report = worker.run_series(variants, self.search["frames"], mode="reuse_only")
            self.assertTrue(report["complete"], report["issues"])
            self.assertFalse(any(report["costs"]["model_calls"].values()))
            return report

        local = replay(job["settings"], profiles)
        shipped = replay(self.job["settings"], self.plan["profiles"])

        def keys(report):
            return {(a["stage"], a["computation_key"], a["model_key"]) for a in report["plan"]["actions"]}

        self.assertEqual(keys(local), keys(shipped))
        self.assertEqual({key for _, key, _ in keys(local)}, set(self.session.pins))
        self.assertEqual(len(keys(local)), 16)
        for letter in "ABCDEF":
            before, after = (report["results"][letter]["frames"] for report in (local, shipped))
            self.assertEqual(len(before), 4)
            for frame in before:
                for field in ("merged_tags", "regions", "parity", "geometry"):
                    self.assertEqual(before[frame][field], after[frame][field])


class ResourceTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.job = original_job(fixture(self.base, case=self)[0])
        self.sources = self.job["settings"]["yolo_models"]
        for key, path in self.sources.items():
            os.link(path, self.base / key)

    def test_only_known_disabled_sam(self):
        profile = self.job["baseline_profile"]
        for change in (dict(enabled=True), dict(name="unrelated")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                other = deepcopy(profile)
                other["detectors"][-1].update(change)
                delivery_profiles(other, self.job["bounds"])

    def test_hardlinks_only_in_preparation(self):
        dest = self.base / "bundle"
        with self.assertRaisesRegex(ValueError, "private regular"):
            build_package(dest, pilot=self.job)
        with independent_yolo(self.job, parent=self.base) as prepared:
            copies = prepared["settings"]["yolo_models"]
            for name in YOLO:
                self.assertFalse(regular(copies[name]).samefile(self.sources[name]))
            pin = build_package(dest, pilot=prepared)["plan_sha256"]
            self.assertTrue(verify_before_delivery(dest, pin, prepared))
            Path(copies["face"]).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "hash"):
                verify_before_delivery(dest, pin, prepared)
        self.assertFalse(any(Path(p).exists() for p in copies.values()))
        self.assertEqual(Path(self.sources["face"]).read_bytes(), b"face")

    def test_reject_source_or_copy_changes(self):
        for target in ("before", "during", "copy"):
            path = Path(self.sources["face"])
            path.write_bytes(b"bad" if target == "before" else b"face")

            def copy(src, out, length):
                face = Path(src.name) == path
                out.write(b"bad" if face and target == "copy" else src.read())
                if face and target == "during":
                    Path(src.name).write_bytes(b"changed")

            with self.subTest(target=target), patch("shutil.copyfileobj", copy), self.assertRaises(ValueError):
                with independent_yolo(self.job, parent=self.base):
                    self.fail()
            self.assertFalse(list(self.base.glob("pilot-yolo-*")))

    def test_reject_linked_ancestor_and_reparse(self):
        source = Path(self.sources["person"])
        workspace = self.base / "workspace"
        workspace.mkdir()
        nested = self.base / "models"
        nested.mkdir()
        os.link(source, nested / source.name)
        source = nested / source.name
        self.sources["person"] = str(source)
        lstat = Path.lstat
        for path, mode, attrs in [(source.parent, stat.S_IFLNK, 0),
                                  (source, stat.S_IFREG, stat.FILE_ATTRIBUTE_REPARSE_POINT)]:
            def linked(p):
                return (SimpleNamespace(st_mode=mode, st_file_attributes=attrs)
                        if p == path else lstat(p))
            with patch.object(Path, "lstat", linked), self.assertRaisesRegex(ValueError, "linked"):
                with independent_yolo(self.job, parent=workspace):
                    self.fail()
