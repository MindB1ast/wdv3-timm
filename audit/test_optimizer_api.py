import hashlib
import json
import os
from pathlib import Path
from shutil import which
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import uvicorn

from audit.test_optimizer_data import png
from audit.test_optimizer_store import plan, versions
from manager.api import create_app
from manager.catalog import Catalog
from manager.optimizer_data import REVEALED_PILOT_IMAGE_SHA256, OptimizerData, image_identity
from manager.optimizer_method import install as install_method
from manager.optimizer_store import OptimizerStore


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
URL = "http://127.0.0.1:8765"
BASE = "/api/optimizer"
VOCAB = b"name,category\nbow,0\nribbon,0\nsafe,9\n"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def candidate(threshold):
    return [{"op": "set_full_threshold", "category": "general", "value": threshold}]


class OptimizerAPITest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.catalog = Catalog(self.root / "manager")
        self.store = OptimizerStore(self.catalog)
        self.data = OptimizerData(self.catalog)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.labels = self.root / "labels"
        self.labels.mkdir()
        self.wd = self.root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"synthetic cache fixture (never loaded)")
        (self.wd / "selected_tags.csv").write_bytes(VOCAB)
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 3, "pretrained_cfg": {"input_size": [3, 32, 32],
            "mean": [0.5] * 3, "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        with self.catalog.open(True) as db:
            db.executemany("INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)", [
                (image, image_identity(png(index))["pixel_sha256"])
                for index, image in enumerate(sorted(REVEALED_PILOT_IMAGE_SHA256))
            ])
        self.splits = [self.make_split(offset) for offset in (10, 30)]
        defaults = plan()
        defaults["profile"]["tagger"] = {"model": "vit", "labels_sha256": sha(VOCAB)}
        for detector in defaults["profile"]["detectors"]:
            detector["enabled"] = False
        self.profile = self.store.save_profile(defaults["profile"])
        self.operator = "o" * 48
        self.tokens = ["a" * 48, "b" * 48]
        self.grants = {}
        for index, split in enumerate(self.splits):
            self.grants[f"grant-{index}"] = dict(
                **{key: defaults[key] for key in ("hypothesis", "bounds", "metric")},
                budget=dict(defaults["budget"], max_seconds=100, max_attempts=3),
                profile_id=self.profile["id"], split_id=split, token_sha256=sha(self.tokens[index].encode()),
                versions=versions(), conditions=dict(tag_definitions="test", dataset_context="synthetic",
                                                     normalization="canonical"),
                worker=dict(python=str(WORKER), dataset_root=str(self.dataset), wd_models={"vit": str(self.wd)},
                            store_path=str(self.root / f"search-{index}"), attempt_seconds=30, mode="reuse_only"),
                evaluation=dict(store_path=str(self.root / f"evaluation-{index}"), labels_root=str(self.labels),
                                vocabulary=str(self.wd / "selected_tags.csv")),
            )

    def make_split(self, offset):
        frames = []
        for color in range(offset, offset + 4):
            key = f"synthetic-{color}.png"
            raw, reference = png(color), b"bow" + b" " * color
            (self.dataset / key).write_bytes(raw)
            (self.labels / f"synthetic-{color}.txt").write_bytes(reference)
            frames.append(dict(id=key, image_sha256=sha(raw), label_status="verified",
                               label_sha256=sha(reference)))
        return self.data.seal_split(dict(schema_version=1, frames=frames, vocabulary_sha256=sha(VOCAB)),
                                    load_image=lambda name: (self.dataset / name).read_bytes())

    def client(self, *, protected=True):
        if protected:
            (self.catalog.data / "optimizer-access.json").write_text(json.dumps({
                "schema_version": 1, "operator_token_sha256": sha(self.operator.encode()), "grants": self.grants,
            }))
        return TestClient(create_app(self.catalog.data), base_url=URL, headers={"Origin": URL})

    def req(self, method, path, *, token=None, body=None, params=None):
        headers = {} if token is None else {"Authorization": "Bearer " + token}
        return self.http.request(method, path, headers=headers, json=body, params=params)

    def start(self, index=0):
        response = self.req("POST", BASE + "/runs", token=self.tokens[index], body={})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["run"]

    def test_plan_errors_are_distinct_and_redacted(self):
        self.http = self.client()
        path = f"{BASE}/runs/{self.start()}/plan"
        for error, status in (
            (subprocess.TimeoutExpired("worker", 27, stderr=b"private-worker-detail"), 504),
            (subprocess.CalledProcessError(124, "worker", stderr=b"private-worker-detail"), 504),
            (subprocess.CalledProcessError(1, "worker", stderr=b"private-worker-detail"), 409),
        ):
            with self.subTest(status=status), patch("manager.optimizer_api.subprocess.run", side_effect=error) as run:
                response = self.req("POST", path, token=self.tokens[0],
                                    body={"candidates": [candidate(.4)], "check_cache": True})
                self.assertEqual(response.status_code, status, response.text)
                self.assertNotIn("private-worker-detail", response.text)
                run.assert_called_once()

    def test_invalid_worker_fields_never_reach_agent(self):
        self.http = self.client()
        path = f"{BASE}/runs/{self.start()}/plan"
        zero = dict(wd_full=0, wd_crop=0, yolo_geometry=0, sam_geometry=0)
        valid = json.dumps([dict(ready=True, estimated_calls=zero, deferred_regions=0,
                                 invalid_inputs=0, missing_resources=0)])
        for raw in (valid.replace('"wd_full"', '"PRIVATE"'),
                    valid.replace('"ready": true', '"ready": "PRIVATE", "ready": true'),
                    valid.replace('"wd_crop": 0', '"wd_crop": "PRIVATE", "wd_crop": 0'),
                    valid.replace('"wd_crop": 0', '"wd_crop": false'),
                    valid.replace('"ready":', '"PRIVATE": 0, "ready":')):
            with self.subTest(raw=raw), patch("manager.optimizer_api.subprocess.run",
                                               return_value=subprocess.CompletedProcess([], 0, raw)):
                response = self.req("POST", path, token=self.tokens[0],
                                    body={"candidates": [candidate(.4)], "check_cache": True})
                self.assertEqual(response.status_code, 409)
                self.assertNotIn("PRIVATE", response.text)

    def test_isolation_on_entire_app_and_scoped_run_creation(self):
        self.http = self.client()
        with self.catalog.open() as db:
            closed = db.execute("SELECT frame_id,ref FROM optimizer_split_frames WHERE part='closed'").fetchone()
        token = self.tokens[0]
        for path in ("/api/roots", "/api/picture/1", "/api/inspect/1", "/api/provenance/1",
                     "/api/horde/image/1", "/api/optimizer-review/queue", BASE + "/operator/missing"):
            for credential in (None, token):
                with self.subTest(path=path, credential=credential):
                    self.assertEqual(self.req("GET", path, token=credential).status_code, 403)
        for path in ("/api/scan", "/api/activate", BASE + "/operator/runs/fake/final",
                     BASE + "/operator/runs/fake/evaluate", "/api/optimizer-review/activation/initialize",
                     "/api/optimizer-review/activation/candidates/fake/accept",
                     "/api/optimizer-review/activation/rollback"):
            self.assertEqual(self.req("POST", path, token=token, body={}).status_code, 403)
        self.assertEqual(self.req("GET", "/api/roots", token=self.operator).status_code, 200)
        login = self.http.post(BASE + "/operator/session", data={"token": self.operator}, follow_redirects=False)
        self.assertEqual(login.status_code, 303)
        self.assertEqual(self.http.get("/api/roots").status_code, 200)
        self.assertEqual(self.req("GET", "/api/roots", token=token).status_code, 403)
        for injection in ({"split_id": self.splits[1]}, {"frames": [closed["frame_id"]]},
                          {"profile_id": self.profile["id"]}, {"versions": {}}, {"owner": "operator"}):
            self.assertEqual(self.req("POST", BASE + "/runs", token=token, body=injection).status_code, 403)
        self.assertEqual(self.req("GET", BASE + "/catalog", token=token, params={"goal": "bow"}).status_code, 200)
        self.assertEqual(self.req("GET", BASE + "/catalog", token=token,
                                  params={"goal": "bow", "roots": "C:/"}).status_code, 403)
        first, second = self.start(), self.start(1)
        self.assertEqual(first, self.start())
        self.assertNotEqual(first, second)
        self.assertEqual(self.req("GET", BASE + "/runs", token=token).json(), {"runs": [first]})
        path = f"{BASE}/runs/{second}"
        for method, suffix, body in (("GET", "/report", None), ("GET", "/frames", None),
                                     ("POST", "/memory", {}), ("POST", "/plan", {"candidates": [candidate(.4)]}),
                                     ("POST", "/series/enqueue", {"candidates": [candidate(.4)]})):
            self.assertEqual(self.req(method, path + suffix, token=token, body=body).status_code, 403)
        self.assertEqual(self.req("POST", f"{BASE}/runs/{first}/series/install",
                                  token=token, body={}).status_code, 403)

    def test_frames_queue_and_memory_fail_closed_after_changes(self):
        self.http = self.client()
        token = self.tokens[0]
        path = f"{BASE}/runs/{self.start()}"
        with self.catalog.open() as db:
            closed = db.execute("SELECT frame_id,ref FROM optimizer_split_frames WHERE split=? AND part='closed'",
                                (self.splits[0],)).fetchone()
        page = self.req("GET", path + "/frames", token=token, params={"limit": 1}).json()
        frame = page["frames"][0]["ref"]
        self.assertEqual(page["next"], frame)
        self.assertNotIn(closed["frame_id"], json.dumps(page))
        self.assertEqual(self.req("GET", path + "/frames", token=token,
                                  params={"after": closed["ref"]}).status_code, 403)
        self.assertEqual(self.req("GET", path + f"/frames/{closed['ref']}/preview", token=token).status_code, 403)
        self.assertEqual(self.req("GET", path + f"/frames/{frame}/preview", token=token,
                                  params={"version": 1}).status_code, 403)
        self.assertEqual(self.req("GET", path + f"/frames/{frame}/preview", token=token).status_code, 200)
        self.assertEqual(self.req("POST", path + "/memory", token=token,
                                  body={"frame_ref": closed["ref"]}).status_code, 403)
        self.assertEqual(self.req("POST", path + "/memory", token=token,
                                  body={"history": [closed["ref"]]}).status_code, 403)
        response = self.req("POST", path + "/series/enqueue", token=token, body={
            "candidates": [[{"op": "set_sam_query", "detector": "ribbon_sam", "prompt": closed["ref"]}]],
        })
        self.assertEqual(response.status_code, 403)
        self.assertNotIn(closed["ref"], response.text)
        self.assertEqual(self.req("POST", path + "/series/enqueue", token=token,
                                  body={"candidates": [candidate(.4)]}).status_code, 200)
        with self.catalog.open() as db:
            row = db.execute("SELECT frame_body FROM optimizer_split_frames WHERE ref=?",
                             (frame,)).fetchone()
            search = json.loads(row["frame_body"])
        selected = self.dataset / search["id"]
        original = selected.read_bytes()
        selected.write_bytes((self.dataset / closed["frame_id"]).read_bytes())
        self.assertEqual(self.req("GET", path + f"/frames/{frame}/preview", token=token).status_code, 403)
        selected.write_bytes(original)
        self.data.reveal_identities([("pixel", search["pixel_sha256"])], source="test", reason="post-enqueue")
        for method, suffix, body in (("GET", "/frames", None), ("GET", "/report", None),
                                     ("POST", "/memory", {}), ("POST", "/series/resume", {}),
                                     ("POST", "/series/advance", {})):
            self.assertEqual(self.req(method, path + suffix, token=token, body=body).status_code, 403)
        self.assertEqual(self.store.attempts(path.rsplit("/", 1)[-1]), [])

    def test_unconfigured_app_never_reexposes_sealed_catalog(self):
        self.http = self.client(protected=False)
        self.assertEqual(self.http.get("/api/health").status_code, 200)
        self.assertEqual(self.http.get("/api/roots").status_code, 403)
        self.assertEqual(self.http.get(BASE + "/plan").status_code, 403)

    def test_optimizer_method_remains_pinned_and_agent_cannot_change_it(self):
        first = install_method(self.catalog, "Начальная методика")
        self.assertEqual(install_method(self.catalog, "Начальная методика"), first)
        self.grants["grant-0"]["method_id"] = first
        self.http = self.client()
        token = self.tokens[0]
        run = self.start()
        policy = self.req("GET", BASE + "/plan", token=token).json()
        self.assertEqual(policy["method"]["version"], first)
        second = install_method(self.catalog, "Новая методика")
        self.assertNotEqual(first, second)
        url = f"{BASE}/runs/{run}/method"
        self.assertEqual(self.req("GET", url, token=token).json(), policy["method"])
        self.assertEqual(self.req("GET", url, token=token, params={"version": second}).status_code, 403)
        self.assertEqual(self.req("GET", url, token=self.tokens[1]).status_code, 403)
        self.assertEqual(self.req("POST", "/api/methods", token=token, body={}).status_code, 403)

    @unittest.skipUnless(WORKER.is_file(), "Local optimizer worker Python is unavailable")
    def test_real_queue_memory_and_separate_one_shot_evaluation(self):
        grant = self.grants["grant-0"]
        with self.catalog.open() as db:
            from manager.optimizer_data import search_snapshot
            selection = search_snapshot(db, self.splits[0])["frames"]
        worker_settings = dict(grant["worker"])
        for key in ("python", "attempt_seconds"):
            worker_settings.pop(key)
        seed = """
import json,sys
from Scripts.artifact_store import ArtifactStore
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_versions import observed_versions
req=json.load(sys.stdin)
settings=req['settings']
print(json.dumps(observed_versions(settings)))
mode=settings.pop('mode')
store=ArtifactStore(settings.pop('dataset_root'), settings.pop('store_path'))
def wd(images):
    return [dict(general={'bow':.5,'ribbon':.15},character={},ratings={'safe':.95}) for _ in images]
executor=CandidateExecutor(store, **settings, hooks={'wd':wd})
assert executor.run(req['profile'],req['frames'])['complete']
"""
        child = subprocess.run([WORKER, "-c", seed], cwd=ROOT, timeout=60, check=True, capture_output=True,
                               input=json.dumps(dict(settings=worker_settings, frames=selection,
                                                     profile=self.profile["profile"])).encode())
        grant["versions"] = json.loads(child.stdout)
        self.http = self.client()
        token = self.tokens[0]
        path = f"{BASE}/runs/{self.start()}"
        body = {"candidates": [candidate(.35), candidate(.6)]}
        planned = self.req("POST", path + "/plan", token=token, body=dict(body, check_cache=True))
        self.assertEqual(planned.status_code, 200, planned.text)
        self.assertTrue(all(entry["ready"] for entry in planned.json()["cache"]))
        self.assertEqual(self.req("POST", path + "/series/enqueue", token=token, body=body).status_code, 200)
        self.assertEqual(self.req("POST", path + "/series/advance", token=token, body={}).status_code, 200)
        progress = self.req("GET", path + "/report", token=token).json()
        self.assertEqual([item["state"] for item in progress["items"]], ["completed", "completed"], progress)
        self.assertNotIn("receipt", json.dumps(progress))
        comparison = self.req("POST", path + "/memory/compare", token=token, body={"baseline": 0, "candidate": 1})
        self.assertEqual(comparison.status_code, 200, comparison.text)
        matches = self.req("POST", path + "/memory", token=token, body={"tag": "bow"}).json()
        self.assertEqual(matches["items"][0]["trial_ref"], comparison.json()["trial_ref"])
        self.assertEqual(matches["items"][0]["deltas"][0]["tag"], "bow")
        operator_path = path.replace(BASE, BASE + "/operator", 1)
        self.assertEqual(self.req("POST", operator_path + "/final", token=token, body={"position": 1}).status_code, 403)
        self.assertEqual(self.req("POST", operator_path + "/final", token=self.operator,
                                  body={"position": 1}).status_code, 200)
        self.assertEqual(self.req("POST", path + "/memory", token=token, body={}).status_code, 403)
        self.assertEqual(self.req("GET", path + "/report", token=token).json()["evaluation"], "pinned")
        self.assertEqual(self.req("POST", operator_path + "/evaluate", token=self.operator, body={}).status_code, 200)
        result = self.req("GET", operator_path + "/evaluation", token=self.operator)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["status"], "evaluated", result.text)
        self.assertFalse(result.json()["eligible"])
        self.assertTrue(Path(grant["evaluation"]["store_path"], "index.sqlite3").is_file())
        summary = self.req("GET", path + "/report", token=token).json()
        self.assertEqual(summary, {"run": path.rsplit("/", 1)[-1], "evaluation": "reported"})
        self.assertEqual(self.req("GET", operator_path + "/evaluation", token=token).status_code, 403)
        self.assertEqual(self.req("POST", operator_path + "/evaluate", token=self.operator, body={}).status_code, 403)

    @unittest.skipUnless(which("uv"), "uv is unavailable for the MCP stdio test")
    def test_scoped_mcp_over_stdio_and_http(self):
        self.http = self.client()
        foreign_run = self.start(1)
        with self.catalog.open() as db:
            closed = db.execute(
                "SELECT frame_id,ref FROM optimizer_split_frames WHERE split=? AND part='closed'",
                (self.splits[0],),
            ).fetchone()
        with socket.create_server(("127.0.0.1", 0)) as bound:
            port = bound.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(self.http.app, access_log=False, log_level="error",
                                                    proxy_headers=False))
            thread = Thread(target=server.run, kwargs={"sockets": [bound]}, daemon=True)
            thread.start()
            env = dict(os.environ, WDV3_MANAGER_PORT=str(port), WDV3_OPTIMIZER_TOKEN=self.tokens[0],
                       CHECK_FOREIGN_RUN=foreign_run, CHECK_CLOSED_REF=closed["ref"],
                       CHECK_CLOSED_NAME=closed["frame_id"])
            probe = """
import asyncio, json, os
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def check():
    params = StdioServerParameters(command="uv", args=["run", "--offline", "--script",
        "wdv3_optimizer_mcp.py"], env=dict(os.environ))
    async with stdio_client(params) as io, ClientSession(*io) as session:
        await session.initialize()
        names = {tool.name for tool in (await session.list_tools()).tools}
        assert {"optimizer_runs", "optimizer_frames", "optimizer_preview",
                "optimizer_report", "optimizer_memory"} <= names, names
        assert all(name.startswith("optimizer_") for name in names), names
        created = await session.call_tool("optimizer_runs", {"create": True})
        assert not created.isError, created
        run = (created.structuredContent or json.loads(created.content[0].text))["run"]
        frames = await session.call_tool("optimizer_frames", {"run": run})
        assert not frames.isError, frames
        visible = (frames.structuredContent or json.loads(frames.content[0].text))["frames"][0]["ref"]
        image = await session.call_tool("optimizer_preview", {"run": run, "frame_ref": visible})
        assert not image.isError and image.content[0].mimeType == "image/png", image
        assert (await session.call_tool("optimizer_preview", {"run": run, "frame_ref": visible,
            "version": 1})).isError
        assert (await session.call_tool("optimizer_runs", {"create": True,
            "split_id": os.environ["CHECK_CLOSED_REF"]})).isError
        assert (await session.call_tool("optimizer_frames", {"run": os.environ["CHECK_FOREIGN_RUN"]})).isError
        denied = await session.call_tool("optimizer_preview", {"run": run, "frame_ref": os.environ["CHECK_CLOSED_REF"]})
        assert denied.isError and os.environ["CHECK_CLOSED_NAME"] not in denied.model_dump_json()
        assert (await session.call_tool("optimizer_memory", {"run": run,
            "frame_ref": os.environ["CHECK_CLOSED_REF"]})).isError
        assert (await session.call_tool("propose_caption", {"image": 1})).isError

async def main():
    await asyncio.wait_for(check(), timeout=40)

asyncio.run(main())
"""
            try:
                child = subprocess.run(
                    ["uv", "run", "--offline", "--no-project", "--with", "mcp==1.30.0",
                     "--with", "httpx==0.29.0", "python", "-c", probe],
                    cwd=ROOT, env=env, capture_output=True, timeout=60, encoding="utf-8")
                self.assertEqual(child.returncode, 0, child.stderr)
            finally:
                server.should_exit = True
                thread.join(10)
