# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp==1.30.0", "pillow==13.0.0", "fastapi==0.168.1", "uvicorn==0.57.0"]
# ///
"""Run from the repository root: uv run --script audit/check_region_huge.py [--inference]

Offline readiness of the WD profile `huge` over stdio MCP against a throwaway
Manager: named missing files, refusal before any worker spawn, vit/big kept.
`--inference` adds the real CPU run on a temporary synthetic image: timing,
worker peak memory, full-frame and crop tagging at general 0.35, and profile
separation from vit. Nothing is downloaded and no keys are read; the worker
runs with HF_HUB_OFFLINE=1 and allow_download=False.
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manager.api import create_app
from manager.catalog import Catalog
from manager.region_jobs import RegionJobs, required_files

ROOT = Path(__file__).resolve().parents[1]
HUGE = "animetimm/convnextv2_huge.dbv4-full"
FRAME = [0, 0, 800, 600]
CROP = [40, 100, 460, 520]
GENERAL, CHARACTER = 0.35, 0.75

# Polls the region worker process from the project venv (psutil lives there)
# and keeps writing its findings so the driver survives a hard kill.
POLLER = r"""
import json, sys, time
import psutil
deadline = time.time() + float(sys.argv[1])
out = sys.argv[2]
best = {}
while time.time() < deadline:
    seen = False
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = p.info["cmdline"] or []
        except Exception:
            continue
        if "Scripts.region_worker" not in cmd:
            continue
        try:
            rss = p.memory_info().rss
            peak = getattr(p.memory_full_info(), "peak_wset", 0)
        except Exception:
            continue
        seen = True
        best["pid"] = p.pid
        best["rss_mb"] = max(best.get("rss_mb", 0.0), rss / 2**20)
        if peak:
            best["peak_wset_mb"] = max(best.get("peak_wset_mb", 0.0), peak / 2**20)
    if best and not seen:
        break
    with open(out, "w", encoding="utf8") as stream:
        json.dump(best, stream)
    time.sleep(0.4)
with open(out, "w", encoding="utf8") as stream:
    json.dump(best, stream)
"""


def synthetic(path):
    """Temporary test frame: white field, red disc, blue box, green triangle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (800, 600), "white") as canvas:
        draw = ImageDraw.Draw(canvas)
        draw.ellipse((90, 150, 410, 470), fill=(196, 32, 40))
        draw.rectangle((470, 90, 720, 260), fill=(28, 58, 148))
        draw.polygon([(300, 560), (200, 430), (430, 430)], fill=(26, 122, 64))
        canvas.save(path, "PNG")


def populate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("selected_tags.csv", "config.json", "model.safetensors"):
        (folder / name).write_bytes(b"stub")


@contextmanager
def manager_session(data, models):
    """In-process Manager on a free port, torn down with its listener."""
    app = create_app(data, models=models)
    config = json.loads((ROOT / "opencode.json").read_text())
    cmd = config["mcp"]["servers"]["wdv3"]["command"]
    with socket.create_server(("127.0.0.1", 0)) as sock:
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        params = StdioServerParameters(
            command=cmd[0],
            args=cmd[1:],
            env={**os.environ, "WDV3_MANAGER_PORT": str(sock.getsockname()[1])},
        )
        thread.start()
        try:
            yield params, sock.getsockname()[1]
        finally:
            server.should_exit = True
            thread.join(8)


def poller(out, deadline_s):
    venv = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return subprocess.Popen(
        [str(venv), "-c", POLLER, str(deadline_s), str(out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def wait_ready(read, image, job_id, limit_s):
    while True:
        state = await read("region_result", image=image, job=job_id)
        if state["state"] != "running":
            return state
        if limit_s <= 0:
            return state
        limit_s -= 1
        await asyncio.sleep(1)


async def call(mcp, name, /, **args):
    result = await mcp.call_tool(name, args)
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


async def failure(mcp, name, /, **args):
    result = await mcp.call_tool(name, args)
    assert result.isError, result.content
    return result.content[0].text


async def profile_check(root):
    """Task 1.1: readiness payload, named missing files, refusal, vit/big kept."""
    # The gate must hold for an unknown profile and for pinned booleans.
    assert RegionJobs.ready(None) is False
    assert RegionJobs.ready(False) is False
    assert RegionJobs.ready(True) is True
    assert RegionJobs.ready({"ready": False, "missing": ["preprocess.json"]}) is False
    assert RegionJobs.ready({"ready": True, "missing": []}) is True
    data, folder, stub = root / "db", root / "dataset", root / "models"
    synthetic(folder / "image.png")
    for name in ("wd-vit-tagger-v3", "wd-eva02-large-tagger-v3"):
        populate(stub / name)
    huge = stub / "animetimm" / "convnextv2_huge.dbv4-full"
    populate(huge)  # preprocess.json deliberately absent.
    Catalog(data).scan(Catalog(data).register(folder, False))
    os.environ["WDV3_REGION_MODELS"] = str(stub)
    report = {}
    with manager_session(data, stub) as (params, _):
        async with stdio_client(params) as io, ClientSession(*io) as mcp:
            await mcp.initialize()
            profiles = await call(mcp, "region_profiles")
            assert set(profiles) == {"vit", "big", "huge"}
            assert profiles["vit"] == {
                "model": "wd-vit-tagger-v3",
                "ready": True,
                "missing": [],
            }
            assert profiles["big"] == {
                "model": "wd-eva02-large-tagger-v3",
                "ready": True,
                "missing": [],
            }
            assert profiles["huge"]["model"] == HUGE
            assert profiles["huge"]["ready"] is False
            assert profiles["huge"]["missing"] == ["preprocess.json"]
            frame = await call(mcp, "inspect_frame", image=1)
            areas = await call(
                mcp,
                "propose_regions",
                image=1,
                parent=frame["version"],
                stamp=frame["stamp"],
                operations=[
                    {"name": "frame", "alias": "frame", "bbox": FRAME},
                    {"name": "crop", "alias": "crop", "bbox": CROP},
                ],
                reason="huge readiness probe",
            )
            body = {
                "image": 1,
                "version": areas["draft"],
                "stamp": frame["stamp"],
                "items": [{"key": areas["aliases"]["frame"], "padding": 0}],
            }
            refusal = await failure(mcp, "tag_regions", **body, profile="huge")
            assert "preprocess.json" in refusal and HUGE in refusal, refusal
            for name in required_files(HUGE):
                (huge / name).unlink(missing_ok=True)
            broken = await call(mcp, "region_profiles")
            assert broken["huge"]["missing"] == required_files(HUGE)
            assert broken["huge"]["ready"] is False
            again = await failure(mcp, "tag_regions", **body, profile="huge")
            for name in ("model.safetensors", "config.json"):
                assert name in again, again
            assert broken["vit"]["ready"] and broken["big"]["ready"]
            populate(huge)
            (huge / "preprocess.json").write_bytes(b"stub")
            complete = await call(mcp, "region_profiles")
            assert complete["huge"]["ready"] is True
            assert complete["huge"]["missing"] == []
            assert await failure(mcp, "tag_regions", **body, profile="nonexistent")
            assert not (data / "region-jobs" / "1").exists(), "worker spawned"
            report = {
                "profiles_incomplete_kit": profiles,
                "refusal": refusal,
                "missing_weights_dictionary_profile": broken["huge"]["missing"],
                "refusal_all_files": again,
                "profiles_complete_stub": complete["huge"],
                "vit_big_unchanged": {
                    "vit": profiles["vit"],
                    "big": profiles["big"],
                },
                "worker_spawned": False,
            }
    # No interpreter: readiness must still list missing names, and every
    # start must refuse safely instead of crashing on the missing list.
    (huge / "preprocess.json").unlink()
    os.environ["WDV3_REGION_PYTHON"] = str(root / "no-python.exe")
    try:
        with manager_session(data, stub) as (params, _):
            async with stdio_client(params) as io, ClientSession(*io) as mcp:
                await mcp.initialize()
                offline = await call(mcp, "region_profiles")
                assert set(offline) == {"vit", "big", "huge"}
                assert all(not entry["ready"] for entry in offline.values())
                assert offline["vit"]["missing"] == []
                assert offline["big"]["missing"] == []
                assert offline["huge"]["model"] == HUGE
                assert offline["huge"]["missing"] == ["preprocess.json"]
                named = await failure(mcp, "tag_regions", **body, profile="huge")
                assert "preprocess.json" in named, named
                (huge / "preprocess.json").write_bytes(b"stub")
                offline_complete = await call(mcp, "region_profiles")
                assert all(not entry["ready"] for entry in offline_complete.values())
                assert offline_complete["huge"]["missing"] == []
                interpreter = await failure(mcp, "tag_regions", **body, profile="huge")
                assert "интерпретатор" in interpreter, interpreter
                unknown = await failure(mcp, "tag_regions", **body, profile="nonexistent")
                assert "WD" in unknown, unknown
                assert not (data / "region-jobs" / "1").exists(), "worker spawned"
                report["no_interpreter"] = {
                    "ready_any": False,
                    "huge_missing_listed": offline["huge"]["missing"],
                    "refusal_names_missing_file": named,
                    "refusal_interpreter": interpreter,
                    "unknown_profile_refusal": unknown,
                }
    finally:
        os.environ.pop("WDV3_REGION_PYTHON", None)
    return report


async def inference_check(root):
    """Tasks 1.2/1.3: real CPU huge run, timing, memory, crop consistency."""
    data, folder = root / "db", root / "dataset"
    synthetic(folder / "image.png")
    models = (ROOT / "models/taggers").resolve()
    kit = {
        name: (models / HUGE / name).stat().st_size
        for name in required_files(HUGE)
        if (models / HUGE / name).is_file()
    }
    assert list(kit) == required_files(HUGE), f"incomplete local kit: {kit}"
    Catalog(data).scan(Catalog(data).register(folder, False))
    os.environ["WDV3_REGION_MODELS"] = str(models)
    report = {"kit_files_bytes": kit}
    with manager_session(data, models) as (params, port):
        async with stdio_client(params) as io, ClientSession(*io) as mcp:
            await mcp.initialize()

            async def read(name, /, **args):
                result = await mcp.call_tool(name, args)
                assert not result.isError, result.content
                return json.loads(result.content[0].text)

            profiles = await read("region_profiles")
            assert all(profiles[key]["ready"] for key in ("vit", "big", "huge"))
            report["profiles"] = profiles
            frame = await read("inspect_frame", image=1)
            areas = await read(
                "propose_regions",
                image=1,
                parent=frame["version"],
                stamp=frame["stamp"],
                operations=[
                    {"name": "frame", "alias": "frame", "bbox": FRAME},
                    {"name": "crop", "alias": "crop", "bbox": CROP},
                ],
                reason="staged pilot huge measurement",
            )
            keys = areas["aliases"]
            report["thresholds"] = {"general": GENERAL, "character": CHARACTER}
            report["jobs"] = {}
            jobs = {}
            for label, profile, keys_per_item, deadline in (
                ("huge_full", "huge", [keys["frame"]], 360),
                ("huge_crop", "huge", [keys["crop"]], 360),
                ("vit_control", "vit", [keys["frame"], keys["frame"], keys["crop"]], 180),
            ):
                sample = root / f"{label}.json"
                watch = poller(sample, deadline)
                try:
                    started = time.perf_counter()
                    job = await read(
                        "tag_regions",
                        image=1,
                        version=areas["draft"],
                        stamp=frame["stamp"],
                        items=[{"key": key, "padding": 0} for key in keys_per_item],
                        profile=profile,
                        general=GENERAL,
                        character=CHARACTER,
                    )
                    state = await wait_ready(read, 1, job["id"], deadline - 15)
                finally:
                    try:
                        watch.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        watch.kill()
                        watch.wait(5)
                seconds = round(time.perf_counter() - started, 1)
                assert state["state"] == "ready", state.get("reason")
                expected = HUGE if profile == "huge" else "vit"
                assert state["profile"] == expected, state["profile"]
                assert state["rules"] == {
                    "region_gen_threshold": GENERAL,
                    "region_char_threshold": CHARACTER,
                }
                assert len(state["tags"]) == len(keys_per_item)
                identity = state["model"]
                assert len(identity["weights_sha256"]) == 64
                if profile == "huge":
                    assert identity["transform"]["repo_id"] == HUGE
                else:
                    assert (
                        identity["transform"]["repo_id"] == "SmilingWolf/wd-vit-tagger-v3"
                    )
                memory = (
                    json.loads(sample.read_text("utf8")) if sample.exists() else {}
                )
                jobs[label] = state
                report["jobs"][label] = {
                    "seconds": seconds,
                    "profile": expected,
                    "memory": memory,
                    "tags": state["tags"],
                    "views": [view["window"] for view in state["views"]],
                    "weights_sha256": identity["weights_sha256"],
                }
            full, crop, vit = (
                jobs["huge_full"],
                jobs["huge_crop"],
                jobs["vit_control"],
            )
            assert full["views"][0]["window"] == FRAME
            assert crop["views"][0]["window"] == CROP
            assert vit["views"][0]["window"] == FRAME
            assert vit["views"][1]["window"] == FRAME
            assert vit["views"][2]["window"] == CROP
            assert vit["tags"][0] == vit["tags"][1], "route not deterministic"
            full_tags, crop_tags = set(full["tags"][0]), set(crop["tags"][0])
            assert full_tags and crop_tags, "empty huge tags on synthetic frame"
            assert (
                full["model"]["weights_sha256"] == crop["model"]["weights_sha256"]
            ), "huge runs used different weights"
            url = f"http://127.0.0.1:{port}"
            with httpx.Client(
                base_url=url, headers={"origin": url}, trust_env=False
            ) as api:
                rows = api.get(
                    "/api/region-wd/1", params={"version": areas["draft"]}
                ).raise_for_status().json()
            assert len(rows) == 5, rows
            by_profile = {}
            for row in rows:
                by_profile.setdefault(row["profile"], []).append(row)
            assert len(by_profile[HUGE]) == 2 and len(by_profile["vit"]) == 3
            assert {row["id"] for row in by_profile[HUGE]} == {
                full["id"],
                crop["id"],
            }
            for row in by_profile[HUGE]:
                source = full if row["id"] == full["id"] else crop
                assert row["tags"] == source["tags"][0]
                assert row["stale"] is False
            report["consistency"] = {
                "same_weights_sha256": True,
                "shared_tags_full_crop": sorted(full_tags & crop_tags),
                "full_only": sorted(full_tags - crop_tags),
                "crop_only": sorted(crop_tags - full_tags),
                "duplicated_region_identical": True,
                "windows_match_bboxes": True,
            }
            report["separation"] = {
                "rows_total": len(rows),
                "huge_rows": len(by_profile[HUGE]),
                "vit_rows": len(by_profile["vit"]),
            }
    return report


async def run(inference):
    reports = {}
    with tempfile.TemporaryDirectory(dir=str(ROOT / "temp")) as work:
        reports["profiles"] = await profile_check(Path(work))
    if inference:
        with tempfile.TemporaryDirectory(dir=str(ROOT / "temp")) as work:
            reports["inference"] = await inference_check(Path(work))
    for name, report in reports.items():
        target = ROOT / "temp" / (
            "region-huge-mcp.json" if name == "inference" else "region-huge-profiles.json"
        )
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=float),
            encoding="utf8",
        )
        print(f"{name}: report saved to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(run("--inference" in sys.argv))
    print("REGION HUGE: OK")
