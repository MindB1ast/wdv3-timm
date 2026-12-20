"""End-to-end profile acceptance with fixture inference and the real Manager."""

import json
import sys
import unittest
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from Scripts.artifact_store import ArtifactStore
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_export import portable_profile
from Scripts.optimizer_versions import observed_versions
from Scripts.workflow_api import normalized_image, runtime_module
from audit.test_optimizer_activation import PREFIX, VOCABULARY
from audit.test_optimizer_data import png
from audit.test_optimizer_review import AGENT, KEY, ORIGIN
from audit.test_optimizer_store import plan
from manager.api import create_app
from manager.catalog import Catalog
from manager.optimizer_activation import OptimizerActivation
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_contract import canonical, digest, profile_digest
from manager.optimizer_data import AccessContext, OptimizerData, _frames, search_snapshot
from manager.optimizer_evaluation import OptimizerEvaluator, executor_predictor
from manager.optimizer_planner import policy_options
from manager.optimizer_store import OptimizerStore

GRAPH = Path(__file__).resolve().parents[1] / "examples/WDV3 Optimizer Parity.json"


def checksum(raw):
    return sha256(raw).hexdigest()


def fixture_wd(images):
    return [{"general": {"bow": 0.75, "ribbon": 0.40}, "character": {}, "ratings": {}}
            for _ in images]


class OptimizerAcceptanceTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.frames = self.root / "dataset"
        self.frames.mkdir()
        self.labels = self.root / "reference"
        self.labels.mkdir()
        wd = self.root / "wd"
        wd.mkdir()
        self.vocabulary = wd / "selected_tags.csv"
        self.vocabulary.write_bytes(VOCABULARY)
        (wd / "model.safetensors").write_bytes(b"fixture only: no load")
        (wd / "config.json").write_text(json.dumps({
            "num_classes": 2, "pretrained_cfg": {"input_size": [3, 32, 32],
                                                "mean": [0.5] * 3, "std": [0.5] * 3,
                                                "interpolation": "bilinear"},
        }), encoding="utf-8")
        self.catalog = Catalog(self.root / "manager")
        store = OptimizerStore(self.catalog)
        optimizer_data = OptimizerData(self.catalog)
        pilot = [png(index) for index in range(4)]
        self.enterContext(patch("manager.optimizer_data.REVEALED_PILOT_IMAGE_SHA256",
                                frozenset(map(checksum, pilot))))
        optimizer_data.register_pilot_pixels(pilot)

        frames = []
        for index in range(10, 16):
            name = f"sample-{index}"
            raw = png(index)
            # Complete frame-level labels over the two-tag vocabulary.
            # Distinct formatting gives each reviewed fixture file its own identity.
            reference = b'{"tags":["bow","ribbon"],"regions":null}' + b" " * index
            (self.frames / f"{name}.png").write_bytes(raw)
            (self.frames / f"{name}.txt").write_bytes(b"legacy caption: preserve\n")
            (self.labels / f"{name}.json").write_bytes(reference)
            frames.append({
                "id": f"{name}.png", "image_sha256": checksum(raw), "group": name,
                "label_status": "verified", "label_sha256": checksum(reference),
            })
        self.protected = self.hashes()
        self.split = optimizer_data.seal_split(
            {"schema_version": 1, "frames": frames, "vocabulary_sha256": checksum(VOCABULARY)},
            load_image=lambda name: (self.frames / name).read_bytes(),
        )
        with self.catalog.open() as db:
            search = search_snapshot(db, self.split)["frames"]
            closed = [item for item, _ in _frames(db, self.split, "closed")]
        self.assertEqual(len(search), 3)
        self.assertEqual(len(closed), 3)
        for key in ("id", "image_sha256", "pixel_sha256", "label_sha256", "group"):
            self.assertTrue({row[key] for row in search}.isdisjoint(row[key] for row in closed))
        self.search_ids = {row["id"] for row in search}
        self.closed_ids = {row["id"] for row in closed}

        base = plan()
        base["profile"].update(tagger={"model": "vit", "labels_sha256": checksum(VOCABULARY)}, detectors=[])
        base["profile"]["full"]["gen_threshold"] = 0.5
        base["hypothesis"].update(targets={"tags": ["ribbon"]}, changes=[
            {"op": "set_full_threshold", "category": "general", "value": 0.30},
        ])
        base["bounds"]["detectors"] = []
        base["metric"].update(metric="Recall", direction="maximize", min_samples=3, min_coverage=1.0,
                              min_improvement=0.25, allowed_regressions={"Precision": 0})
        self.base = store.save_profile(base["profile"])["id"]
        self.search_cache = ArtifactStore(self.frames, self.root / "search-cache")
        self.evaluation_cache = ArtifactStore(self.frames, self.root / "evaluation-cache")
        worker = {"python": sys.executable, "dataset_root": str(self.frames),
                  "store_path": str(self.search_cache.root), "wd_models": {"vit": str(wd)},
                  "attempt_seconds": 15}
        self.worker = worker
        self.versions = observed_versions(worker)
        grant = {
            "token_sha256": checksum(AGENT.encode()), "split_id": self.split, "profile_id": self.base,
            "versions": self.versions, "worker": worker,
            "evaluation": {"store_path": str(self.evaluation_cache.root), "labels_root": str(self.labels),
                           "vocabulary": str(self.vocabulary), "label_files": {
                               row["id"]: Path(row["id"]).with_suffix(".json").as_posix() for row in frames
                           }},
            **{key: base[key] for key in ("hypothesis", "bounds", "metric", "budget")},
        }
        config = {"schema_version": 1, "operator_token_sha256": checksum(KEY.encode()),
                  "grants": {"fixture": grant}}
        (self.catalog.data / "optimizer-access.json").write_text(canonical(config), encoding="utf-8")
        access = OptimizerAccess(self.catalog)
        self.run = access.create_run("fixture")
        self.activation = OptimizerActivation(self.catalog, access)
        self.client = TestClient(create_app(self.catalog.data, models=self.root / "no-model-assets"),
                                 base_url=ORIGIN, headers={"origin": ORIGIN})
        self.assertEqual(self.client.post("/api/optimizer/operator/session", data={"token": KEY},
                                          follow_redirects=False).status_code, 303)
        self.post(PREFIX + "/initialize", {"profile": self.base, "expected_revision": 0})
        queue = access.queues["fixture"]
        queue.enqueue(self.run, [base["hypothesis"]["changes"]])

        def fixture_worker(directory):
            request = json.loads((directory / "request.json").read_bytes())
            self.assertEqual({row["id"] for row in request["frames"]}, self.search_ids)
            self.python_result = self.executor(self.search_cache).run(
                request["profile"], request["frames"], run_id=request["attempt"],
            )
            self.assertTrue(self.python_result["complete"], self.python_result["issues"])
            receipt = {"schema_version": 1, "attempt": request["attempt"], "request_digest": digest(request),
                       "complete": True, "seconds": 1, "cost": 0, "report": self.python_result}
            (directory / "receipt.json").write_text(canonical(receipt), encoding="utf-8")

        with patch.object(queue.worker, "launch", side_effect=fixture_worker):
            self.assertTrue(queue.advance(self.run)["complete"])
        self.post(f"/api/optimizer/operator/runs/{self.run}/final", {"position": 0})

    def hashes(self):
        return {path.relative_to(self.root).as_posix(): checksum(path.read_bytes())
                for path in (*self.frames.iterdir(), *self.labels.iterdir(), self.vocabulary)}

    def executor(self, cache):
        return CandidateExecutor(cache, wd_models=self.worker["wd_models"], hooks={"wd": fixture_wd})

    def post(self, url, body, status=200):
        result = self.client.post(url, json=body)
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def verify_final(self, *, match):
        values = self.activation.export_inputs(self.run, 1)
        candidate = values["profile"]
        portable, _ = portable_profile(candidate)
        package = self.root / "package"
        package.mkdir()
        preset = {"schema_version": 1, "options": policy_options(candidate),
                  "inference": self.executor(self.search_cache).inference_settings(candidate)}
        graph = GRAPH.read_bytes()
        files = {"profile.json": canonical(portable).encode(), "preset.json": canonical(preset).encode(),
                 "workflow.json": graph}
        for name, raw in files.items():
            (package / name).write_bytes(raw)
        manifest = {
            "schema_version": 1, "profile_digest": profile_digest(candidate),
            "portable_digest": profile_digest(portable), "previous": values["previous"], "preset": "preset.json",
            "files": {name: checksum(raw) for name, raw in files.items()},
        }
        raw = canonical(manifest).encode()
        (package / "manifest.json").write_bytes(raw)
        export = self.activation.register_export(self.run, 1, package, checksum(raw))
        # Execute the existing ComfyUI filter/report implementation against
        # persisted evidence; no new graph, graph execution or model load here.
        runtime = runtime_module()
        namespace = runtime.__package__
        filters = import_module(namespace + ".comfy_evidence")
        reports = import_module(namespace + ".comfy_reports")
        options = dict(preset["options"])
        if not match:
            options["general_threshold"] = 0.5
        filtered = []
        calculator = runtime.PersistentCalculator(self.search_cache, preset["inference"], hooks={
            "wd": lambda _: self.fail("ComfyUI replay attempted model inference"),
        })
        try:
            for name in sorted(self.search_ids):
                with normalized_image(self.frames / name) as image:
                    evidence, reused = calculator.compute_image(image, mode="reuse_only", relative_path=name)
                self.assertTrue(reused["complete"], reused)
                self.assertTrue(all(action["status"] == "reused" for action in reused["actions"]))
                filtered.append(filters.apply_filters(evidence, options).data())
        finally:
            calculator.close()
        payload = filtered[0] | {"frames": [frame for result in filtered for frame in result["frames"]]}
        rendered = reports.make_report(filters.Bundle.pack("results", payload))
        report_path = reports.export_report(rendered, self.root / "comfy-replay", "acceptance", True, False, False)["json"]
        check = self.activation.record_check(export, report_path)
        self.assertIs(check["matched"], match, check)
        if not match:
            self.assertEqual({item.get("field") for item in check["issues"]}, {"tags", "rules"}, check)
        self.assertEqual(GRAPH.read_bytes(), graph)

        adapter = executor_predictor(self.executor(self.evaluation_cache), read_versions=lambda: self.versions)

        def evaluate(profile, frames, load_image, versions):
            self.assertEqual({row["id"] for row in frames}, self.closed_ids)
            return adapter(profile, frames, load_image, versions)

        result = OptimizerEvaluator(self.catalog).evaluate(
            AccessContext("evaluation", self.split, self.run),
            load_image=lambda name: (self.frames / name).read_bytes(),
            load_label=lambda name: (self.labels / Path(name).with_suffix(".json")).read_bytes(),
            vocabulary_bytes=VOCABULARY, predict=evaluate,
        )
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["independent_groups"], 3)
        for branch, (tp, fn) in {"full": (3, 3), "regional_base": (3, 3), "candidate": (6, 0)}.items():
            summary = result["scores"][branch]
            self.assertEqual((summary["TP"], summary["FP"], summary["FN"], summary["coverage"]), (tp, 0, fn, 1))
        return check

    def test_matched_candidate_accepts_and_rolls_back_without_changes_to_inputs(self):
        check = self.verify_final(match=True)
        target = f"{PREFIX}/candidates/{self.run}"
        view = self.client.get(target).json()
        self.assertTrue(view["can_accept"])
        accepted = self.post(target + "/accept", {"expected_revision": 1, "check": check["check"]})
        self.assertNotEqual(accepted["profile"], self.base)
        self.assertEqual(accepted["profile_digest"], view["digest"])
        self.assertEqual(self.hashes(), self.protected)
        restored = self.post(PREFIX + "/rollback", {"expected_revision": accepted["id"]})
        self.assertEqual(restored["profile"], self.base)
        self.assertEqual(self.hashes(), self.protected)

    def test_unmatched_report_refuses_even_eligible_candidate_and_preserves_inputs(self):
        check = self.verify_final(match=False)
        target = f"{PREFIX}/candidates/{self.run}"
        self.assertFalse(self.client.get(target).json()["can_accept"])
        self.assertIn("не совпали", self.post(
            target + "/accept", {"expected_revision": 1, "check": check["check"]}, status=409
        )["detail"])
        history = self.client.get(PREFIX).json()["history"]
        self.assertEqual([(row["operation"], row["profile"]) for row in history], [("initialize", self.base)])
        self.assertEqual(self.hashes(), self.protected)
