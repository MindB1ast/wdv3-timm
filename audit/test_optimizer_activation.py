import contextlib
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from Scripts.optimizer_export import portable_profile
from Scripts.optimizer_parity import frame_signature
from Scripts.optimizer_versions import observed_versions
from audit.test_optimizer_data import png
from audit.test_optimizer_review import AGENT, KEY, ORIGIN, run_manager_browser
from audit.test_optimizer_store import plan
from manager.api import create_app
from manager.catalog import Catalog
from manager.optimizer_activation import ActivationError, OptimizerActivation, main
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_contract import canonical, profile_digest
from manager.optimizer_data import AccessContext, OptimizerData, search_snapshot
from manager.optimizer_evaluation import OptimizerEvaluator
from manager.optimizer_store import OptimizerStore

PREFIX = "/api/optimizer-review/activation"
VOCABULARY = b"name,category\nbow,0\nribbon,0\n"


class ActivationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "manager"
        self.dataset = self.root / "frames"
        self.labels = self.root / "labels"
        self.dataset.mkdir()
        self.labels.mkdir()
        self.weights = self.root / "fixture-model" / "model.safetensors"
        self.weights.parent.mkdir()
        self.weights.write_bytes(b"fixture weights")
        label_vocabulary = self.root / "selected_tags.csv"
        label_vocabulary.write_bytes(VOCABULARY)
        self.catalog = Catalog(self.data)
        self.store = OptimizerStore(self.catalog)
        pilot = [png(color) for color in range(4)]
        self.enterContext(patch("manager.optimizer_data.REVEALED_PILOT_IMAGE_SHA256",
                                frozenset(sha256(raw).hexdigest() for raw in pilot)))
        optimizer_data = OptimizerData(self.catalog)
        optimizer_data.register_pilot_pixels(pilot)
        frames = []
        for color in range(10, 14):
            name = f"sample-{color}.png"
            raw, labels = png(color), b"bow, ribbon" + b" " * color
            (self.dataset / name).write_bytes(raw)
            (self.labels / f"sample-{color}.txt").write_bytes(labels)
            frames.append({
                "id": name, "image_sha256": sha256(raw).hexdigest(),
                "label_status": "verified", "label_sha256": sha256(labels).hexdigest(),
            })
        vocabulary = sha256(VOCABULARY).hexdigest()
        self.split = optimizer_data.seal_split(
            {"schema_version": 1, "frames": frames, "vocabulary_sha256": vocabulary},
            load_image=self.load_image,
        )
        raw_plan = plan()
        raw_plan["profile"]["tagger"]["labels_sha256"] = vocabulary
        raw_plan["metric"].update(
            metric="Recall", direction="maximize", min_improvement=0.1, min_samples=2, min_coverage=0.5
        )
        self.base = self.store.save_profile(raw_plan["profile"])["id"]
        worker = {"python": sys.executable, "dataset_root": str(self.dataset),
                  "store_path": str(self.root / "search-cache"),
                  "wd_models": {"fixture": str(self.weights.parent)}, "attempt_seconds": 1}
        bound_versions = observed_versions(worker)
        config = {
            "schema_version": 1, "operator_token_sha256": sha256(KEY.encode()).hexdigest(),
            "grants": {"fixture": {
                "token_sha256": sha256(AGENT.encode()).hexdigest(), "profile_id": self.base, "split_id": self.split,
                "versions": bound_versions, "worker": worker,
                "evaluation": {"store_path": str(self.root / "evaluation-cache"), "labels_root": str(self.labels),
                               "vocabulary": str(label_vocabulary)},
                **{key: raw_plan[key] for key in ("hypothesis", "bounds", "metric", "budget")},
            }},
        }
        config_path = self.data / "optimizer-access.json"
        config_path.write_text(canonical(config), encoding="utf-8")
        access = OptimizerAccess(self.catalog)
        self.run = access.create_run("fixture")
        self.activation = OptimizerActivation(self.catalog, access)
        self.evaluator = OptimizerEvaluator(self.catalog)
        self.access = AccessContext("evaluation", self.split, self.run)
        self.attempt = self.store.reserve_attempt(self.run, [
            {"op": "set_full_threshold", "category": "general", "value": 0.42}
        ])["attempt"]["id"]
        self.report_path = self.root / "report.json"
        with self.catalog.open(True) as db:
            (hashed,) = db.execute("SELECT profile_digest FROM optimizer_repeats WHERE attempt=?", (self.attempt,)).fetchone()
            db.execute("INSERT INTO optimizer_series(run,request_digest,worker_digest) VALUES(?,?,?)",
                       (self.run, "fixture", "fixture"))
            db.execute("INSERT INTO optimizer_queue_items(run,position,changes) VALUES(?,0,'[]')", (self.run,))
            db.execute(
                """INSERT INTO optimizer_dispatches(attempt,run,position,request_digest,seconds_limit)
                VALUES(?,?,0,?,1)""", (self.attempt, self.run, "dispatch")
            )
            samples = search_snapshot(db, self.split)["frames"]
        # A controlled parity report with real signatures and the queue's receipt format.
        report_frames = [{
            "relative_path": item["id"], "full_image": {"general": {"bow": 0.8}},
            "merged_tags": {"general": {"bow": 0.8}}, "pixel_identity": item["pixel_sha256"],
            "model": {"identity": "fixture"}, "geometry": {"yolo": [], "sam": []},
            "detectors": {}, "settings": {"sources": [], "options": {}}, "decisions": [],
        } for item in samples]
        self.report = {"schema_version": 1, "stage": "results", "frames": report_frames}
        self.report_path.write_text(canonical(self.report), encoding="utf-8")
        result = {
            "run_id": self.attempt, "plan": {"profile_digest": hashed},
            "frames": {frame["relative_path"]: {"complete": True, "parity": frame_signature(frame)}
                       for frame in report_frames},
        }
        receipt = {"schema_version": 1, "attempt": self.attempt, "request_digest": "dispatch",
                   "complete": True, "seconds": 0.5, "cost": 0.0, "report": result}
        receipt_path = self.data / "optimizer-queue" / self.attempt / "receipt.json"
        receipt_path.parent.mkdir(parents=True)
        raw = canonical(receipt).encode()
        receipt_path.write_bytes(raw)
        self.store.link_artifact(self.attempt, "optimizer_receipt", str(receipt_path), sha256(raw).hexdigest())
        self.store.update_attempt(self.attempt, state="completed", result={"seconds": 0.5, "cost": 0.0})
        self.evaluator.pin_final(self.access, self.attempt)
        self.activation.initialize(0, self.base, author="operator")

    def load_image(self, name):
        return (self.dataset / name).read_bytes()

    def load_label(self, name):
        return (self.labels / Path(name).with_suffix(".txt")).read_bytes()

    def evaluate(self, *, winning=True, missing=False):
        def predict(profile, frames, load_image, versions):
            candidate = profile["full"]["gen_threshold"] == 0.42
            rows = frames[1:] if candidate and missing else frames
            return {"profile_digest": profile_digest(profile), "versions": versions, "frames": [
                dict(item, complete=True,
                     tags=["bow", "ribbon"] if winning and candidate else [] if missing else ["bow"])
                for item in rows
            ]}

        return self.evaluator.evaluate(
            self.access, load_image=self.load_image, load_label=self.load_label,
            vocabulary_bytes=VOCABULARY, predict=predict,
        )

    def package(self, *, wrong_previous=False):
        values = self.activation.export_inputs(self.run, 1)
        package = self.root / "export"
        package.mkdir()
        portable, _ = portable_profile(values["profile"])
        files = {
            "profile.json": canonical(portable).encode(), "preset.json": b"{}",
            "workflow.json": (Path(__file__).resolve().parents[1] / "examples/WDV3 Optimizer Parity.json").read_bytes(),
        }
        for filename, raw in files.items():
            (package / filename).write_bytes(raw)
        manifest = {
            "schema_version": 1, "profile_digest": profile_digest(values["profile"]),
            "portable_digest": profile_digest(portable), "preset": "preset.json",
            "previous": values["previous"] if not wrong_previous else {"version_id": 999, "digest": "a" * 64},
            "files": {name: sha256(value).hexdigest() for name, value in files.items()},
        }
        raw = canonical(manifest).encode()
        (package / "manifest.json").write_bytes(raw)
        return package, sha256(raw).hexdigest()

    def check(self):
        package, checksum = self.package()
        registered = self.activation.register_export(self.run, 1, package, checksum)
        return self.activation.record_check(registered, self.report_path)

    def test_trusted_cli_check_concurrent_accept_and_rollback(self):
        self.assertTrue(self.evaluate()["eligible"])
        package, checksum = self.package()
        with contextlib.redirect_stdout(StringIO()) as output:
            main(["--data", str(self.data), "register", self.run, "1", str(package), checksum])
        registered = json.loads(output.getvalue())["export"]
        with contextlib.redirect_stdout(StringIO()) as output:
            main(["--data", str(self.data), "compare", str(registered), str(self.report_path)])
        check = json.loads(output.getvalue())
        self.assertTrue(check["matched"])

        def accept():
            try:
                return self.activation.accept(self.run, 1, check["check"], author="operator")
            except ActivationError:
                return None

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: accept(), range(2)))
        accepted = [item for item in results if item is not None]
        self.assertEqual(len(accepted), 1)
        self.assertNotEqual(accepted[0]["profile"], self.base)
        self.assertEqual(self.activation.rollback(2, author="operator")["profile"], self.base)
        with self.assertRaises(ActivationError):
            self.activation.accept(self.run, 3, check["check"], author="operator")
        self.assertEqual([row["operation"] for row in self.activation.state()["history"]],
                         ["rollback", "accept", "initialize"])

    def test_no_accept_without_evaluation_or_after_failed_evaluation(self):
        check = self.check()
        with self.assertRaisesRegex(ActivationError, "не завершена"):
            self.activation.accept(self.run, 1, check["check"], author="operator")
        self.assertFalse(self.evaluate(winning=False)["eligible"])
        with self.assertRaisesRegex(ActivationError, "не разрешает"):
            self.activation.accept(self.run, 1, check["check"], author="operator")
        self.assertEqual(self.activation.state()["revision"], 1)

    def test_unrelated_export_and_mismatched_comfy_report(self):
        self.evaluate()
        package, checksum = self.package(wrong_previous=True)
        with self.assertRaisesRegex(ActivationError, "другому кандидату или основанию"):
            self.activation.register_export(self.run, 1, package, checksum)
        raw = json.loads((package / "manifest.json").read_bytes())
        raw["previous"] = {"version_id": self.base, "digest": self.store.profile(self.base)["digest"]}
        encoded = canonical(raw).encode()
        (package / "manifest.json").write_bytes(encoded)
        export = self.activation.register_export(self.run, 1, package, sha256(encoded).hexdigest())
        self.report["frames"][0]["merged_tags"]["general"] = {"ribbon": 0.8}
        self.report_path.write_text(canonical(self.report), encoding="utf-8")
        bad = self.activation.record_check(export, self.report_path)
        self.assertFalse(bad["matched"])
        with self.assertRaisesRegex(ActivationError, "не совпали"):
            self.activation.accept(self.run, 1, bad["check"], author="operator")

    def test_partial_coverage_cannot_activate_even_if_metric_policy_allows_it(self):
        result = self.evaluate(missing=True)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["scores"]["candidate"]["coverage"], 0.5)
        check = self.check()
        with self.assertRaisesRegex(ActivationError, "не полностью"):
            self.activation.accept(self.run, 1, check["check"], author="operator")

    def test_stale_reference_or_changed_verified_report(self):
        self.evaluate()
        check = self.check()
        target = next(iter(self.labels.glob("*.txt")))
        original = target.read_bytes()
        target.write_bytes(original + b" revised")
        with self.assertRaisesRegex(ActivationError, "Разметка изменилась"):
            self.activation.accept(self.run, 1, check["check"], author="operator")
        target.write_bytes(original)
        old_weights = self.weights.read_bytes()
        self.weights.write_bytes(b"changed weights")
        with self.assertRaisesRegex(ActivationError, "Версии моделей"):
            self.activation.accept(self.run, 1, check["check"], author="operator")
        self.weights.write_bytes(old_weights)
        self.report_path.write_text(canonical(self.report) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ActivationError, "Артефакты сверки"):
            self.activation.accept(self.run, 1, check["check"], author="operator")

    def test_operator_route_denies_agent_and_proof_parameters(self):
        check = self.check()
        app = create_app(self.data, models=self.root / "models")
        client = TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN})
        accept = f"{PREFIX}/candidates/{self.run}/accept"
        request = {"expected_revision": 1, "check": check["check"]}
        for endpoint, body in ((accept, request), (PREFIX + "/rollback", {"expected_revision": 1})):
            self.assertEqual(client.post(endpoint, json=body, headers={"authorization": f"Bearer {AGENT}"}).status_code, 403)
        client.post("/api/optimizer/operator/session", data={"token": KEY})
        self.assertEqual(client.post(accept, json=request | {"matched": True, "eligible": True}).status_code, 422)
        self.assertEqual(client.post(accept, json=request).status_code, 409)

    @unittest.skipUnless(os.getenv("WDV3_REVIEW_BROWSER"), "Set WDV3_REVIEW_BROWSER to run Chromium smoke test")
    def test_browser_activate_and_restore(self):
        self.assertTrue(self.evaluate()["eligible"])
        self.assertTrue(self.check()["matched"])
        before = {path: path.read_bytes() for path in (*self.labels.glob("*.txt"), *self.dataset.glob("*.png"))}
        run_manager_browser(create_app(self.data, models=self.root / "models"), self.root, KEY, "activation")
        self.assertEqual(self.activation.state()["history"][0]["profile"], self.base)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
