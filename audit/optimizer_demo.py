"""Initialize and run a disposable optimizer demonstration without model weights."""

import argparse
from contextlib import contextmanager, closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time

import httpx
from PIL import Image

from manager.api import create_app
from manager import optimizer_data as data, optimizer_method as methodology
from manager.optimizer_contract import METRIC_EPSILON, METRIC_POLICY_VERSION
from manager.optimizer_store import OptimizerStore
from Scripts.artifact_store import atomic_write

ROOT = Path(__file__).resolve().parents[1]
VOCAB = b"name,category\nbow,0\nribbon,0\nsafe,9\n"


def _png(color):
    with Image.new("RGB", (4, 3), (color, 0, 0)) as image, BytesIO() as raw:
        image.save(raw, format="PNG")
        return raw.getvalue()


def _write(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2).encode(), create_only=True)


def _secret(path, value):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as file:
        file.write(value)


def initialize(root, python, *, memory=True):
    root = Path(root).resolve()
    python = Path(python).resolve(strict=True)
    if not python.is_file():
        raise ValueError("Worker Python executable is unavailable")
    root.mkdir(exist_ok=False)
    work = root / "synthetic-inputs"
    work.mkdir()
    model = root / "fixture-model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic fixture; never load as weights")
    (model / "selected_tags.csv").write_bytes(VOCAB)
    _write(model / "config.json", {"num_classes": 3, "pretrained_cfg": {
        "input_size": [3, 32, 32], "mean": [0.5] * 3, "std": [0.5] * 3, "interpolation": "bilinear",
    }})
    create_app(root / "manager")
    from manager.catalog import Catalog
    catalog = Catalog(root / "manager")
    repository = OptimizerStore(catalog)
    method = methodology.install(catalog, (ROOT / "docs/optimizer-method.md").read_text("utf8"))
    frames = []
    for color in range(10, 16):
        name, raw = f"synthetic-{color}.png", _png(color)
        label = b"bow" + b" " * color
        (work / name).write_bytes(raw)
        (work / f"synthetic-{color}.txt").write_bytes(label)
        frames.append(dict(id=name, image_sha256=sha256(raw).hexdigest(),
                           label_status="verified", label_sha256=sha256(label).hexdigest()))
    with catalog.open(True) as db:
        # This registry is only for a newly created synthetic fixture. Real
        # splits must register the exact pilot and legacy originals.
        db.executemany("INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)", [
            (key, data.image_identity(_png(index))["pixel_sha256"])
            for index, key in enumerate(sorted(data.REVEALED_PILOT_IMAGE_SHA256))
        ])
    split = data.OptimizerData(catalog).seal_split(
        dict(schema_version=1, vocabulary_sha256=sha256(VOCAB).hexdigest(), frames=frames),
        load_image=lambda name: (work / name).read_bytes())
    profile = dict(schema_version=1, name="Synthetic WD baseline", detectors=[],
                   tagger={"model": "vit", "labels_sha256": sha256(VOCAB).hexdigest()},
                   full={"gen_threshold": 0.6, "char_threshold": 0.75})
    saved = repository.save_profile(profile)
    worker = dict(python=str(python), workspace=str(ROOT), dataset_root=str(work),
                  wd_models={"vit": str(model)}, store_path=str(root / "search-cache"),
                  attempt_seconds=30, mode="reuse_only")
    with catalog.open() as db:
        search = data.search_snapshot(db, split)["frames"]
        # Generate the independent fixture's raw scores into its own cache.
        # This is deliberately separate from the searchable fixture cache.
        closed = [{"id": row["frame_id"], "image_sha256": row["image_sha256"]} for row in db.execute(
            "SELECT frame_id,image_sha256 FROM optimizer_split_frames WHERE split=? AND part='closed'",
            (split,),
        )]
    evaluation_cache = root / "evaluation-cache"
    seed = subprocess.run([python, "-m", "audit.optimizer_demo_seed"], cwd=ROOT, check=True,
                          input=json.dumps(dict(worker=worker, profile=profile, frames=search,
                                                evaluation_cache=str(evaluation_cache), closed=closed)).encode(),
                          capture_output=True, timeout=90)
    versions = json.loads(seed.stdout)
    low, high = (secrets.token_urlsafe(32) for _ in range(2))
    ranges = {key: {"min": a, "max": b} for key, a, b in (
        ("threshold", .2, .8), ("confidence", 0, 1), ("mask_threshold", 0, 1),
        ("padding_px", 0, 10), ("padding_fraction", 0, 1), ("padding_percent", 0, 100),
        ("min_mask_area_px", 1, 100), ("max_regions", 1, 10),
    )}
    grant = dict(token_sha256=sha256(low.encode()).hexdigest(), split_id=split, profile_id=saved["id"],
                 method_id=method, worker=worker, versions=versions,
                 hypothesis=dict(schema_version=1, problem="В синтетике теряется bow",
                                 change="Проверить порог", expected_effect="Вернуть bow",
                                 targets={"tags": ["bow", "ribbon"]}),
                 bounds=dict(schema_version=1, operations=["set_full_threshold"], detectors=[], fields=[],
                             classes=[], ranges=ranges),
                 metric=dict(schema_version=1, metric="Recall", direction="maximize", epsilon=METRIC_EPSILON,
                             policy_version=METRIC_POLICY_VERSION, min_coverage=1, min_samples=2,
                             min_improvement=.01, allowed_regressions={}),
                 budget=dict(schema_version=1, max_candidates=3, max_attempts=3, max_seconds=120, max_cost=0),
                 conditions=dict(tag_definitions="fixture-v1", dataset_context="synthetic", normalization="v1"),
                 evaluation=dict(store_path=str(evaluation_cache), labels_root=str(work),
                                 vocabulary=str(model / "selected_tags.csv")))
    _write(catalog.data / "optimizer-access.json", dict(
        schema_version=1, operator_token_sha256=sha256(high.encode()).hexdigest(), grants={"demo": grant},
    ))
    _secret(root / "agent.token", low)
    _secret(root / "operator.token", high)
    _write(root / "fixture.json", dict(schema_version=1, mode="synthetic", method=method))
    if memory:
        with serve(root) as origin, _client(origin, low) as client:
            run = _seed_memory(client)
        _write(root / "seeded-run.json", {"run": run})


@contextmanager
def serve(root):
    with closing(socket.create_server(("127.0.0.1", 0))) as sock:
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with subprocess.Popen([sys.executable, "-m", "manager", "--serve", "--data", str(root / "manager"),
                           "--port", str(port)], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
        try:
            with httpx.Client(base_url=origin, trust_env=False, timeout=1) as health:
                deadline = time.monotonic() + 20
                while child.poll() is None and time.monotonic() < deadline:
                    try:
                        if health.get("/api/health").is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(.15)
                else:
                    raise RuntimeError("Isolated Manager did not start")
            yield origin
        finally:
            if child.poll() is None:
                child.terminate()


def _client(origin, token):
    return httpx.Client(base_url=origin + "/api/optimizer/", trust_env=False, timeout=30,
                        headers={"Origin": origin, "Authorization": "Bearer " + token})


def _seed_memory(client):
    run = client.post("runs", json={}).raise_for_status().json()["run"]
    route = f"runs/{run}"
    candidates = [[dict(op="set_full_threshold", category="general", value=value)] for value in (.6, .35)]
    client.post(route + "/series/enqueue", json={"candidates": candidates}).raise_for_status()
    client.post(route + "/series/advance", json={}).raise_for_status()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        report = client.get(route + "/report").raise_for_status().json()
        if report["complete"]:
            if any(row["state"] != "completed" for row in report["items"]):
                raise RuntimeError("Synthetic series did not complete successfully")
            break
        time.sleep(.3)
    else:
        raise RuntimeError("Synthetic series did not finish")
    client.post(route + "/memory/compare", json=dict(baseline=0, candidate=1)).raise_for_status()
    return run


@contextmanager
def client_environment(root, origin):
    """Only the agent bearer is inherited by OpenCode; pass it outside the prompt."""
    env = dict(os.environ, WDV3_MANAGER_PORT=origin.rsplit(":", 1)[-1],
               WDV3_OPTIMIZER_TOKEN=(root / "agent.token").read_text().strip())
    env.pop("WDV3_OPERATOR_TOKEN", None)
    yield env


@contextmanager
def private_opencode(cli, env, *, reuse_openai=False):
    with closing(socket.create_server(("127.0.0.1", 0))) as sock:
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    password = secrets.token_urlsafe(32)
    env = dict(env, OPENCODE_DB=":memory:", OPENCODE_PASSWORD=password)
    with subprocess.Popen([cli, "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                          cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
        try:
            with httpx.Client(base_url=url, auth=("opencode", password), trust_env=False, timeout=30) as api:
                deadline = time.monotonic() + 15
                while child.poll() is None and time.monotonic() < deadline:
                    try:
                        if api.get("/api/info").is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(.15)
                else:
                    raise RuntimeError("Private OpenCode server unavailable")
                if reuse_openai:
                    # Authorized reuse of only the OpenAI connection, over pipes
                    # and loopback. Never write credentials or raw errors to disk.
                    export = subprocess.run([cli, "auth", "export", "openai"], cwd=ROOT,
                                            capture_output=True, timeout=15)
                    if export.returncode:
                        raise RuntimeError("Cannot reuse the existing OpenAI connection")
                    credentials = json.loads(export.stdout)
                    record = next((row for row in credentials if row["active"]), None)
                    if record is None:
                        raise RuntimeError("No active OpenAI connection to reuse")
                    response = api.post("/api/credential", json={
                        "integrationID": record["integrationID"], "value": record["value"], "activate": True,
                    })
                    if not response.is_success:
                        raise RuntimeError(f"Private OpenAI connection refused ({response.status_code})")
                    del export, credentials, record, response
                config = json.loads((ROOT / "opencode.json").read_bytes())["mcp"]["servers"]["wdv3-optimizer"]
                response = api.put("/api/experimental/mcp/wdv3-optimizer", json={"config": dict(config, cwd=str(ROOT))})
                if not response.is_success:
                    raise RuntimeError(f"Private MCP registration refused ({response.status_code})")
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    statuses = api.get("/api/mcp").raise_for_status().json()["data"]
                    if any(row["name"] == "wdv3-optimizer" and row["status"]["status"] == "connected"
                           for row in statuses):
                        break
                    time.sleep(.2)
                else:
                    raise RuntimeError("Private optimizer MCP did not connect")
            yield url, env
        finally:
            if child.poll() is None:
                child.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init")
    init.add_argument("directory", type=Path)
    init.add_argument("--python", type=Path, required=True, help="Local worker Python with WDV3 dependencies")
    init.add_argument("--empty-memory", action="store_true")
    run = commands.add_parser("run")
    run.add_argument("directory", type=Path)
    run.add_argument("--opencode", default=shutil.which("opencode"))
    run.add_argument("--prompt")
    run.add_argument("--reuse-openai-connection", action="store_true")
    run.add_argument("--manager-url", help="Existing loopback Manager for an operator-prepared pilot")
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.action == "init":
        initialize(root, args.python, memory=not args.empty_memory)
        print(f"Изолированная фикстура: {root}")
        return
    if not args.opencode:
        parser.error("Provide --opencode PATH to the installed OpenCode CLI")
    from contextlib import nullcontext
    origin = args.manager_url
    if origin is not None:
        import re
        if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", origin):
            parser.error("--manager-url requires http://127.0.0.1:PORT")
    with (serve(root) if origin is None else nullcontext(origin)) as origin, \
            client_environment(root, origin) as env, \
            private_opencode(args.opencode, env, reuse_openai=args.reuse_openai_connection) as (server, env):
        command = [args.opencode, "--server", server]
        if args.prompt:
            command += ["run", "--agent", "wdv3-optimizer", "-m", "openai/gpt-6.2-sol#medium", args.prompt]
        else:
            command += ["mini", "--agent", "wdv3-optimizer", "-m", "openai/gpt-6.2-sol#medium"]
        return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
