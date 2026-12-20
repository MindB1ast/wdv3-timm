"""Synthetic acceptance for audit/staged_measure.py (change add-staged-tagging-pilot).

Проверяет без реального инференса и сети: измерение полного кадра 3.1 с журналом,
переиспользование без пересчёта, возобновление 4.3 после обрыва на каждой точке
(воркер, журнал) без дублей, конфликт изменённого основания без записи и передачу
детекторной базы 3.2 из штатного импорта в начальный черновик ветки от head.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import uvicorn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit import staged_measure
from manager import region_jobs
from manager.api import create_app
from manager.catalog import Catalog
from Scripts.result_files import export_package
from Scripts.result_package import ResultPackage

SCRIPT = Path(staged_measure.__file__)


def frame_package(folder, name, detectors, caption, settings=None):
    """Штатный пакет результата для импорта: те же поля, что даёт YOLO-граф."""
    with Image.open(folder / name) as im:
        rgb = im.convert("RGB")
        buf = BytesIO()
        rgb.save(buf, "PNG")
        frame = {
            "image_path": name,
            "image_size": list(rgb.size),
            "image_png": buf.getvalue(),
            "caption": caption,
        }
    if detectors:
        frame["detectors"] = detectors
    if settings is not None:
        frame["settings"] = settings
    return ResultPackage.from_results(frame)


class StagedMeasure(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.data = self.root / "manager"
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        for n, color in enumerate(
            [(200, 30, 30), (30, 60, 200), (240, 200, 40), (40, 180, 90)], 1
        ):
            Image.new("RGB", (120, 90), color).save(self.dataset / f"{n:02d}.png")
        self.state_path = self.root / "pilot-state.json"
        # Локальные «веса» WD и офлайн-интерпретатор: профиль huge считается готовым
        # по тем же обязательным файлам, что проверяет RegionJobs.profiles().
        models = self.root / "wd-models"
        for name in region_jobs.PROFILES.values():
            folder = models / name
            folder.mkdir(parents=True)
            for file in region_jobs.required_files(name):
                (folder / file).write_bytes(b"fixture")
        old = {
            key: os.environ.get(key)
            for key in ("WDV3_REGION_PYTHON", "WDV3_REGION_MODELS")
        }
        os.environ.update(
            WDV3_REGION_PYTHON=sys.executable, WDV3_REGION_MODELS=str(models)
        )
        self.addCleanup(self._restore_env, old)
        self.worker_tags = {"1girl": 0.9, "red_background": 0.8}
        self.worker_failures = 0
        case = self

        def fake_execute(region_jobs_instance, target, job, path):
            data = json.loads(target.read_text("utf8"))

            def durable(save_path, payload):
                # Poll CLI может на мгновение держать .json открытым на Windows.
                for _ in range(50):
                    try:
                        region_jobs.save(save_path, payload)
                        return
                    except PermissionError:
                        sleep(0.02)
                region_jobs.save(save_path, payload)

            try:
                if case.worker_failures > 0:
                    case.worker_failures -= 1
                    raise ValueError("injected worker failure")
                result = {
                    "model": {"weights_sha256": "f" * 64},
                    "views": [],
                    "scores": [
                        {"general": {}, "character": {}, "ratings": {}}
                        for _ in data["items"]
                    ],
                    "tags": [dict(case.worker_tags) for _ in data["items"]],
                }
                durable(target.with_suffix(".scores.json"), result.pop("scores"))
                durable(target, data | result | {"state": "ready"})
            except ValueError as exc:
                durable(target, data | {"state": "error", "reason": str(exc)})
            finally:
                region_jobs_instance.lock.release()

        worker = patch.object(region_jobs.RegionJobs, "execute", fake_execute)
        worker.start()
        self.addCleanup(worker.stop)
        self.app = create_app(self.data, models=self.root / "knowledge-models")
        self.cat = Catalog(self.data)
        self.cat.scan(self.cat.register(self.dataset, False))
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.sock.close)
        self.port = self.sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_level="error"))
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True
        )
        self.thread.start()
        self.addCleanup(self._stop_server)
        deadline = monotonic() + 30
        while True:
            try:
                httpx.get(
                    f"http://127.0.0.1:{self.port}/api/health",
                    trust_env=False,
                    timeout=2,
                ).raise_for_status()
                break
            except httpx.HTTPError:
                if monotonic() > deadline:
                    raise
                sleep(0.1)
        with self.api() as client:
            client.post(
                "methods",
                json={
                    "name": "pilot",
                    "stage": "tag",
                    "procedure": "пилотная ревизия методики staged-pilot",
                    "reason": "test",
                },
            ).raise_for_status()
            client.post("methods/1/accept", params={"expected": 0}).raise_for_status()

    def _restore_env(self, old):
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _stop_server(self):
        self.server.should_exit = True
        self.thread.join(8)

    def api(self):
        origin = f"http://127.0.0.1:{self.port}"
        return httpx.Client(
            base_url=origin + "/api/", headers={"Origin": origin}, trust_env=False,
            timeout=30,
        )

    def cli(self, *args):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--port",
                str(self.port),
                "--state",
                str(self.state_path),
                "--poll",
                "0.1",
                *map(str, args),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=180,
        )

    def fail_journal_once(self, kind):
        from manager import journal as journal_module

        original = journal_module.record
        state = {"failed": False}

        def flaky(db, attempt):
            if getattr(attempt, "kind", "") == kind and not state["failed"]:
                state["failed"] = True
                raise ValueError("injected journal failure")
            return original(db, attempt)

        patcher = patch.object(journal_module, "record", flaky)
        patcher.start()
        self.addCleanup(patcher.stop)

    def change_basis(self, image):
        with self.api() as client:
            row = client.get(f"history/{image}").json()["image"]
            reply = client.post(
                f"edit/{image}",
                json={"parent": row["head"], "stamp": row["stamp"], "text": "manual edit"},
            )
            reply.raise_for_status()
            return reply.json()

    def versions(self, client, image):
        return client.get(f"history/{image}").json()["versions"]

    # 3.1: отдельный run, отдельная версия с происхождением, журнал, переиспользование.

    def test_full_measure_version_journal_and_reuse(self):
        missing = self.cli("full", "--images", "1", "--profile", "missing")
        self.assertEqual(missing.returncode, 3, missing.stderr)
        self.assertIn("профиль WD 'missing' отсутствует в Manager", missing.stderr)

        run = self.cli("full", "--images", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        frame = json.loads(run.stdout)["frames"][0]
        self.assertEqual(frame["status"], "done")
        self.assertEqual(frame["profile"], "huge")
        self.assertEqual(frame["general"], 0.35)
        region, caption = frame["region_draft"], frame["caption_draft"]
        with self.api() as client:
            profiles = client.get("region-wd").json()
            self.assertTrue(profiles["huge"]["ready"])
            self.assertEqual(profiles["huge"]["model"], "animetimm/convnextv2_huge.dbv4-full")
            self.assertEqual(profiles["huge"]["missing"], [])
            history = client.get("history/1").json()
            self.assertEqual(history["image"]["head"], 1)
            self.assertEqual(history["image"]["stamp"], 1)
            kinds = {v["id"]: v["kind"] for v in history["versions"]}
            self.assertEqual(kinds[region], "Области")
            self.assertEqual(kinds[caption], "Предложение агента")
            state = client.get("version/1", params={"id": caption}).json()
            self.assertEqual(state["tags"], list(self.worker_tags))
            self.assertFalse(state.get("stale"))
            self.assertEqual(
                [(r["bbox"], r["name"]) for r in state["regions"].values()],
                [([0, 0, 120, 90], "full-frame")],
            )
            jobs = client.get("region-wd/1", params={"version": region}).json()
            self.assertEqual(len(jobs), 1)
            self.assertEqual(
                jobs[0]["profile"], "animetimm/convnextv2_huge.dbv4-full"
            )
            self.assertFalse(jobs[0]["stale"])
            page = client.get(
                "attempts", params={"task": "staged-pilot-full-1"}
            ).json()
            self.assertEqual(page["count"], 1)
            attempt = page["items"][0]
            self.assertEqual(attempt["outcome"], "success")
            self.assertEqual(attempt["kind"], "staged_measure")
            self.assertIn("general:0.35", attempt["evidence"])
            self.assertIn("character:0.75", attempt["evidence"])
            self.assertIn(f"job:{frame['job']}", attempt["evidence"])
            self.assertIn("basis:head=1,stamp=1", attempt["evidence"])
            provenance = client.get(
                "provenance/1", params={"version": caption}
            ).json()
            self.assertTrue(
                any(fact.get("run") == frame["run"] for fact in provenance["facts"])
            )
            self.assertEqual(
                sorted(p.name for p in self.dataset.iterdir()),
                ["01.png", "02.png", "03.png", "04.png"],
            )
            self.assertFalse(list(self.dataset.glob("*.txt")))

        again = self.cli("full", "--images", "1")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(json.loads(again.stdout)["frames"][0]["status"], "reuse")
        with self.api() as client:
            self.assertEqual(len(self.versions(client, 1)), 3)
            self.assertEqual(
                len(
                    client.get("region-wd/1", params={"version": region}).json()
                ),
                1,
            )
            self.assertEqual(
                client.get(
                    "attempts", params={"task": "staged-pilot-full-1"}
                ).json()["count"],
                1,
            )

    # 4.3: обрыв между черновиком результата и журналом — возобновление без дублей.

    def test_full_resumes_after_journal_crash_without_duplicates(self):
        self.fail_journal_once("staged_measure")
        first = self.cli("full", "--images", "1")
        self.assertEqual(first.returncode, 3, first.stderr)
        self.assertIn("журнал отклонил", first.stderr)
        with self.api() as client:
            before = {v["id"]: v["kind"] for v in self.versions(client, 1)}
            self.assertEqual(
                sorted(before.values()), ["TXT", "Области", "Предложение агента"]
            )
            self.assertEqual(
                client.get(
                    "attempts", params={"task": "staged-pilot-full-1"}
                ).json()["count"],
                0,
            )
        region = next(k for k, kind in before.items() if kind == "Области")
        caption = next(k for k, kind in before.items() if kind == "Предложение агента")
        run_id = json.loads(self.state_path.read_text("utf8"))["full_run"]
        self.state_path.unlink()  # файл состояния потерян: run восстанавливается из Manager

        second = self.cli("full", "--images", "1")
        self.assertEqual(second.returncode, 0, second.stderr)
        frame = json.loads(second.stdout)["frames"][0]
        self.assertEqual(frame["status"], "done")
        self.assertEqual(frame["region_draft"], region)
        self.assertEqual(frame["caption_draft"], caption)
        self.assertEqual(frame["run"], run_id)
        with self.api() as client:
            self.assertEqual({v["id"]: v["kind"] for v in self.versions(client, 1)}, before)
            self.assertEqual(
                len(client.get("region-wd/1", params={"version": region}).json()),
                1,
            )
            page = client.get(
                "attempts", params={"task": "staged-pilot-full-1"}
            ).json()
            self.assertEqual(page["count"], 1)
            self.assertIn(f"job:{frame['job']}", page["items"][0]["evidence"])

    # 4.3: обрыв на воркере — повтор job без дублирования черновиков.

    def test_full_retries_failed_job_without_duplicate_drafts(self):
        self.worker_failures = 1
        first = self.cli("full", "--images", "1")
        self.assertEqual(first.returncode, 3, first.stderr)
        with self.api() as client:
            before = {v["id"]: v["kind"] for v in self.versions(client, 1)}
            self.assertEqual(sorted(before.values()), ["TXT", "Области"])
            region = next(k for k, kind in before.items() if kind == "Области")
            jobs = client.get("region-wd/1", params={"version": region}).json()
            self.assertEqual([job["state"] for job in jobs], ["error"])

        second = self.cli("full", "--images", "1")
        self.assertEqual(second.returncode, 0, second.stderr)
        frame = json.loads(second.stdout)["frames"][0]
        self.assertEqual(frame["status"], "done")
        self.assertEqual(frame["region_draft"], region)
        with self.api() as client:
            after = {v["id"]: v["kind"] for v in self.versions(client, 1)}
            self.assertEqual(
                sorted(after.values()),
                ["TXT", "Области", "Предложение агента"],
            )
            jobs = client.get("region-wd/1", params={"version": region}).json()
            self.assertEqual(sorted(job["state"] for job in jobs), ["error", "ready"])
            ready = next(job for job in jobs if job["state"] == "ready")
            self.assertEqual(frame["job"], ready["id"])
            page = client.get(
                "attempts", params={"task": "staged-pilot-full-1"}
            ).json()
            self.assertEqual(page["count"], 1)

    # 4.3: изменившееся основание останавливает измерение без записи.

    def test_full_conflict_when_basis_changed(self):
        self.fail_journal_once("staged_measure")
        first = self.cli("full", "--images", "1")
        self.assertEqual(first.returncode, 3, first.stderr)
        with self.api() as client:
            before = {v["id"] for v in self.versions(client, 1)}
        self.change_basis(1)
        with self.api() as client:
            after_edit = {v["id"] for v in self.versions(client, 1)}

        retry = self.cli("full", "--images", "1")
        self.assertEqual(retry.returncode, 2, retry.stderr)
        self.assertIn("основание", retry.stderr)
        with self.api() as client:
            self.assertEqual({v["id"] for v in self.versions(client, 1)}, after_edit)
            self.assertEqual(
                client.get(
                    "attempts", params={"task": "staged-pilot-full-1"}
                ).json()["count"],
                0,
            )
        self.assertTrue(before < after_edit)

    # 3.2: передача базы из штатного импорта в начальный черновик ветки от head.

    def detector_package(self, name, detectors, caption, slot="", settings=None):
        """Штатный пакет одного детектора; каждый запуск графа — свой выходной каталог."""
        directory = self.root / f"run-{slot}" if slot else self.root
        return export_package(
            frame_package(self.dataset, name, detectors, caption, settings), directory
        ).parent

    def test_handoff_from_standard_import(self):
        full = self.cli("full", "--images", "1")
        self.assertEqual(full.returncode, 0, full.stderr)
        full_version = json.loads(full.stdout)["frames"][0]["caption_draft"]
        # У графа один слот: person и face импортируются отдельными пакетами.
        person_pkg = self.detector_package(
            "01.png",
            {
                "person": [
                    {"region_uid": "p", "bbox": [4, 4, 80, 88], "general": {"1girl": 0.9}}
                ]
            },
            "1girl, red background",
            slot="person",
        )
        face_pkg = self.detector_package(
            "01.png",
            {
                "face": [
                    {
                        "region_uid": "f",
                        "bbox": [10, 12, 40, 44],
                        "general": {"blue_eyes": 0.95},
                    },
                    {
                        "region_uid": "e",
                        "parent_region_uid": "f",
                        "bbox": [16, 18, 28, 30],
                        "general": {"half-closed_eyes": 0.9},
                    },
                ]
            },
            "1girl, blue_eyes",
            slot="face",
        )
        with self.api() as client:
            imports = [
                client.post("import/1", params={"path": str(package)}).json()[0]
                for package in (person_pkg, face_pkg)
            ]

        run = self.cli(
            "handoff", "--image", "1", "--import-versions", f"{imports[0]},{imports[1]}"
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["import_versions"], imports)
        self.assertEqual(result["full_version"], full_version)
        regions_draft, caption_draft = result["regions_draft"], result["caption_draft"]
        with self.api() as client:
            history = client.get("history/1").json()
            head = history["image"]["head"]
            self.assertEqual(head, 1)
            self.assertEqual(history["image"]["stamp"], 1)
            rows = {v["id"]: v for v in history["versions"]}
            self.assertEqual(rows[regions_draft]["parent"], head)
            self.assertEqual(rows[caption_draft]["parent"], regions_draft)
            state = client.get("version/1", params={"id": caption_draft}).json()
            # Детерминированный дедуп merged: 1girl один раз, порядок person -> face.
            self.assertEqual(state["tags"], ["1girl", "red background", "blue_eyes"])
            self.assertFalse(state.get("stale"))
            regions = state["regions"]
            self.assertEqual(len(regions), 3)
            person = next(r for r in regions.values() if r["name"] == "person-p")
            face = next(r for r in regions.values() if r["name"] == "face-f")
            eye = next(r for r in regions.values() if r["name"] == "face-e")
            self.assertEqual(person["bbox"], [4, 4, 80, 88])
            self.assertEqual(person["tags"], ["1girl"])
            self.assertEqual(face["bbox"], [10, 12, 40, 44])
            self.assertEqual(face["tags"], ["blue_eyes"])
            self.assertIsNone(face["parent_key"])
            self.assertEqual(eye["bbox"], [16, 18, 28, 30])
            self.assertEqual(eye["tags"], ["half-closed_eyes"])
            self.assertEqual(eye["parent_key"], face["region_key"])
            reason = state["agent_reason"]
            self.assertIn("staged-pilot:handoff:1:caption", reason)
            for vid in imports:
                self.assertIn(f"import:{vid}", reason)
            self.assertIn(f"full:{full_version}", reason)
            progress = client.get(f"tag/progress/{result['run']}").json()
            self.assertEqual(progress["next"]["version"], caption_draft)
            self.assertTrue(progress["next"]["unreported"])
            self.assertFalse(progress["next"]["conflict"])
            page = client.get(
                "attempts", params={"task": "staged-pilot-handoff-1"}
            ).json()
            self.assertEqual(page["count"], 1)
            attempt = page["items"][0]
            self.assertEqual(attempt["outcome"], "success")
            for vid in imports:
                self.assertIn(f"import:{vid}", attempt["evidence"])
            self.assertIn(f"full:{full_version}", attempt["evidence"])
            self.assertIn(
                f"root-tags-source:import:{imports[0]},import:{imports[1]}",
                attempt["evidence"],
            )
            self.assertIn("detector-sources:face,person", attempt["evidence"])
            self.assertIn(f"regions-draft:{regions_draft}", attempt["evidence"])
            # Guard ветки требует parent=head: запись от версии импорта отклоняется.
            rejected = client.post(
                "regions/1",
                json={
                    "parent": imports[1],
                    "stamp": 1,
                    "run": result["run"],
                    "reason": "wrong basis",
                    "operations": [{"name": "bad", "bbox": [1, 1, 8, 8]}],
                },
            )
            self.assertEqual(rejected.status_code, 409)
            self.assertIn("tag_progress", rejected.json()["detail"])

        again = self.cli(
            "handoff", "--image", "1", "--import-versions", f"{imports[0]},{imports[1]}"
        )
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(json.loads(again.stdout)["status"], "reuse")
        with self.api() as client:
            self.assertEqual(len(self.versions(client, 1)), 7)
        self.assertFalse(list(self.dataset.glob("*.txt")))

    # 3.2: ноль регионов у обоих — корневые теги версии полного кадра независимо от merged.

    def test_handoff_without_regions_uses_full_tags(self):
        full = self.cli("full", "--images", "3")
        self.assertEqual(full.returncode, 0, full.stderr)
        full_version = json.loads(full.stdout)["frames"][0]["caption_draft"]
        person_pkg = self.detector_package(
            "03.png", None, "1girl, red background", slot="person"
        )
        face_pkg = self.detector_package("03.png", None, "1girl, solo", slot="face")
        with self.api() as client:
            full_tags = client.get(
                "version/3", params={"id": full_version}
            ).json()["tags"]
            imports = [
                client.post("import/3", params={"path": str(pkg)}).json()[0]
                for pkg in (person_pkg, face_pkg)
            ]
        run = self.cli(
            "handoff", "--image", "3", "--import-versions", f"{imports[0]},{imports[1]}"
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertIsNone(result["regions_draft"])
        self.assertEqual(result["root_tags_source"], f"full:{full_version}")
        self.assertEqual(result["root_tags"], full_tags)
        caption_draft = result["caption_draft"]
        with self.api() as client:
            history = client.get("history/3").json()
            self.assertEqual(history["image"]["head"], 3)
            rows = {v["id"]: v for v in history["versions"]}
            self.assertEqual(rows[caption_draft]["parent"], history["image"]["head"])
            state = client.get("version/3", params={"id": caption_draft}).json()
            # Full, а не объединение merged: у полного кадра другой набор тегов.
            self.assertEqual(state["tags"], full_tags)
            self.assertNotIn("solo", state["tags"])
            self.assertFalse(state.get("regions"))
            self.assertIn("детекций нет", state["agent_reason"])
            attempt = client.get(
                "attempts", params={"task": "staged-pilot-handoff-3"}
            ).json()["items"][0]
            self.assertIn("limitation:no-detector-regions", attempt["evidence"])
            for vid in imports:
                self.assertIn(f"import:{vid}", attempt["evidence"])
            self.assertIn(f"root-tags-source:full:{full_version}", attempt["evidence"])
            self.assertIn("без детекций", attempt["result"])

    # 3.2: детекции есть у одного — merged только детекторов с регионами.

    def test_handoff_uses_merged_only_of_region_having_import(self):
        full = self.cli("full", "--images", "2")
        self.assertEqual(full.returncode, 0, full.stderr)
        full_version = json.loads(full.stdout)["frames"][0]["caption_draft"]
        person_pkg = self.detector_package(
            "02.png",
            {
                "person": [
                    {"region_uid": "p", "bbox": [4, 4, 80, 88], "general": {"1girl": 0.9}}
                ]
            },
            "1girl, red background",
            slot="person",
        )
        face_pkg = self.detector_package("02.png", None, "1girl, solo", slot="face")
        with self.api() as client:
            imports = [
                client.post("import/2", params={"path": str(pkg)}).json()[0]
                for pkg in (person_pkg, face_pkg)
            ]
        run = self.cli(
            "handoff", "--image", "2", "--import-versions", f"{imports[0]},{imports[1]}"
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["full_version"], full_version)
        self.assertEqual(result["regions"], 1)
        self.assertEqual(
            result["root_tags_source"], f"import:{imports[0]}"
        )
        self.assertEqual(result["root_tags"], ["1girl", "red background"])
        caption_draft = result["caption_draft"]
        with self.api() as client:
            state = client.get("version/2", params={"id": caption_draft}).json()
            # Только merged person-импорта; merged face-импорта без регионов исключён.
            self.assertEqual(state["tags"], ["1girl", "red background"])
            self.assertNotIn("solo", state["tags"])
            self.assertEqual(len(state["regions"]), 1)
            attempt = client.get(
                "attempts", params={"task": "staged-pilot-handoff-2"}
            ).json()["items"][0]
            for vid in imports:
                self.assertIn(f"import:{vid}", attempt["evidence"])
            self.assertIn(
                f"root-tags-source:import:{imports[0]}", attempt["evidence"]
            )
            self.assertNotIn(f"root-tags-source:import:{imports[1]}", attempt["evidence"])
            self.assertNotIn("limitation:no-detector-regions", attempt["evidence"])

    # 3.2: регионы есть у обоих, но их merged пусты — корневые теги версии полного кадра.

    def test_handoff_with_regions_but_empty_merged_uses_full_tags(self):
        full = self.cli("full", "--images", "4")
        self.assertEqual(full.returncode, 0, full.stderr)
        full_version = json.loads(full.stdout)["frames"][0]["caption_draft"]
        person_pkg = self.detector_package(
            "04.png",
            {
                "person": [
                    {"region_uid": "p", "bbox": [4, 4, 80, 88], "general": {"1girl": 0.9}}
                ]
            },
            "",
            slot="person",
        )
        face_pkg = self.detector_package(
            "04.png",
            {
                "face": [
                    {"region_uid": "f", "bbox": [10, 12, 40, 44], "general": {"blue_eyes": 0.95}}
                ]
            },
            "",
            slot="face",
        )
        with self.api() as client:
            full_tags = client.get(
                "version/4", params={"id": full_version}
            ).json()["tags"]
            imports = [
                client.post("import/4", params={"path": str(pkg)}).json()[0]
                for pkg in (person_pkg, face_pkg)
            ]
            self.assertEqual(len(set(imports)), 2)
        run = self.cli(
            "handoff", "--image", "4", "--import-versions", f"{imports[0]},{imports[1]}"
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["regions"], 2)
        self.assertEqual(result["root_tags_source"], f"full:{full_version}")
        self.assertEqual(result["root_tags"], full_tags)
        caption_draft = result["caption_draft"]
        with self.api() as client:
            state = client.get("version/4", params={"id": caption_draft}).json()
            self.assertEqual(state["tags"], full_tags)
            self.assertEqual(len(state["regions"]), 2)
            self.assertIn("merged детекторов с регионами пусты", state["agent_reason"])
            attempt = client.get(
                "attempts", params={"task": "staged-pilot-handoff-4"}
            ).json()["items"][0]
            self.assertIn(f"root-tags-source:full:{full_version}", attempt["evidence"])
            self.assertNotIn("limitation:no-detector-regions", attempt["evidence"])
            for vid in imports:
                self.assertIn(f"import:{vid}", attempt["evidence"])

    # 4.3: изменившееся основание останавливает передачу без записи.

    def test_handoff_conflict_when_basis_changed(self):
        self.assertEqual(self.cli("full", "--images", "1").returncode, 0)
        package = self.detector_package(
            "01.png",
            {
                "person": [
                    {"region_uid": "p", "bbox": [4, 4, 80, 88], "general": {"1girl": 0.9}}
                ]
            },
            "1girl",
        )
        with self.api() as client:
            client.post("import/1", params={"path": str(package)}).raise_for_status()
        self.fail_journal_once("staged_handoff")
        first = self.cli("handoff", "--image", "1")
        self.assertEqual(first.returncode, 3, first.stderr)
        with self.api() as client:
            self.assertEqual(
                client.get(
                    "attempts", params={"task": "staged-pilot-handoff-1"}
                ).json()["count"],
                0,
            )
        self.change_basis(1)
        with self.api() as client:
            after_edit = {v["id"] for v in self.versions(client, 1)}

        retry = self.cli("handoff", "--image", "1")
        self.assertEqual(retry.returncode, 2, retry.stderr)
        self.assertIn("Рабочая версия изменилась", retry.stderr)
        with self.api() as client:
            self.assertEqual({v["id"] for v in self.versions(client, 1)}, after_edit)
            self.assertEqual(
                client.get(
                    "attempts", params={"task": "staged-pilot-handoff-1"}
                ).json()["count"],
                0,
            )

    # 4.3: отчёт о первой незавершённой контрольной точке.

    def test_status_reports_first_incomplete_stage(self):
        empty = self.cli("status", "--images", "1,2")
        self.assertEqual(empty.returncode, 0, empty.stderr)
        frames = {f["image"]: f for f in json.loads(empty.stdout)["frames"]}
        self.assertEqual(frames[1]["next"], "full")
        self.assertEqual(frames[2]["next"], "full")
        self.assertFalse(frames[1]["conflict"])
        every = self.cli("status", "--all")
        self.assertEqual(every.returncode, 0, every.stderr)
        self.assertEqual(
            sorted(f["image"] for f in json.loads(every.stdout)["frames"]),
            [1, 2, 3, 4],
        )

        self.assertEqual(self.cli("full", "--images", "1").returncode, 0)
        mid = self.cli("status", "--images", "1,2")
        frames = {f["image"]: f for f in json.loads(mid.stdout)["frames"]}
        self.assertEqual(frames[1]["next"], "handoff")
        self.assertTrue(frames[1]["full"]["done"])
        self.assertEqual(frames[2]["next"], "full")

        package = self.detector_package(
            "01.png",
            {
                "person": [
                    {"region_uid": "p", "bbox": [4, 4, 80, 88], "general": {"1girl": 0.9}}
                ]
            },
            "1girl",
        )
        with self.api() as client:
            client.post("import/1", params={"path": str(package)}).raise_for_status()
        self.assertEqual(self.cli("handoff", "--image", "1").returncode, 0)
        done = self.cli("status", "--images", "1,2")
        frames = {f["image"]: f for f in json.loads(done.stdout)["frames"]}
        self.assertIsNone(frames[1]["next"])
        self.assertTrue(frames[1]["handoff"]["done"])
        self.assertEqual(frames[2]["next"], "full")

    def test_parents_first_orders_and_rejects_cycles(self):
        regions = {
            "c": {"parent_key": "b"},
            "a": {"parent_key": None},
            "b": {"parent_key": "a"},
        }
        self.assertEqual(staged_measure.parents_first(regions), ["a", "b", "c"])
        regions["a"]["parent_key"] = "c"
        with self.assertRaises(staged_measure.Diagnose):
            staged_measure.parents_first(regions)

    def test_dedup_tags_is_deterministic(self):
        chains = [["1girl", "red background"], ["1Girl", "solo"]]
        self.assertEqual(
            staged_measure.dedup_tags(chains), ["1girl", "red background", "solo"]
        )
        self.assertEqual(staged_measure.dedup_tags([]), [])

    def test_merge_imports_preserves_keys(self):
        person = {
            "regions": {"k1": {"bbox": [1, 1, 5, 5], "source": "person"}},
            "tags": ["1girl"],
        }
        face = {
            "regions": {"k2": {"bbox": [2, 2, 6, 6], "source": "face"}},
            "tags": ["blue_eyes"],
        }
        states = {9: person, 12: face}
        api = SimpleNamespace(get=lambda path, id: states[id])
        imports, regions = staged_measure.merge_imports(api, 1, [9, 12])
        self.assertEqual([vid for vid, _ in imports], [9, 12])
        self.assertEqual(sorted(regions), ["k1", "k2"])
        # Тот же ключ с тем же содержимым в обоих импортах — не теряется и не дублируется.
        states[12] = {
            "regions": {"k1": dict(person["regions"]["k1"]), "k2": face["regions"]["k2"]},
            "tags": [],
        }
        imports, regions = staged_measure.merge_imports(api, 1, [9, 12])
        self.assertEqual(sorted(regions), ["k1", "k2"])
        # Тот же ключ с разным содержимым — диагноз вместо молчаливой потери.
        states[12]["regions"]["k1"] = {"bbox": [9, 9, 9, 9], "source": "face"}
        with self.assertRaises(staged_measure.Diagnose):
            staged_measure.merge_imports(api, 1, [9, 12])


if __name__ == "__main__":
    unittest.main()
