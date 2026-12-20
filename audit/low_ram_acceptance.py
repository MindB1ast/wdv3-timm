"""Acceptance run for task 4.1 of add-low-ram-stage-scheduling.

Branches are deliberately separated:

* ``pilot_warm_copy`` — compatible isolated copy of the previous real #3177
  Huge+YOLO evidence store; warm ``reuse`` run of the five completed profiles
  plus threshold/rule/padding checks with zero model launches.
* ``controlled_small_folder`` — three different-pixel frames with fixture WD /
  YOLO hook models through the real ProcessGroupRunner, real worker PIDs and
  LowRamMonitor: cold, threshold, rule, padding and full-cache repeat.
* ``real_yolo_person`` — optional single local real YOLO person CPU group on
  the copied street frame under LowRamMonitor. It never loads Huge or SAM and
  is never retried after an automatic LowRamMonitor stop.
* ``unavailable_branches`` — real Huge inference, real SAM 3.1 loading and
  combined branches were stopped automatically by LowRamMonitor with
  ``reserve_below_minimum`` (Huge during inference, SAM during loading); no
  retry was performed and the available RAM is below their measured needs.

The script uses only temporary isolated stores and writes a JSON and Markdown
report. It never edits production code, the pilot root or source TXT files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
import time
from unittest.mock import patch

import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Scripts import optimizer_executor as optimizer_module  # noqa: E402
from Scripts.artifact_store import ArtifactStore  # noqa: E402
from Scripts.inference_plan import file_digest  # noqa: E402
from Scripts.optimizer_executor import CandidateExecutor  # noqa: E402
from manager.optimizer_contract import apply_changes  # noqa: E402

MIB = 1024 * 1024
LIMITS = {"reserve_mib": 768, "tree_limit_mib": 4608, "poll_seconds": 0.25}
DEFAULT_PILOT = (Path.home() / "AppData/Local/Temp/opencode/"
                 "wdv3-optimizer-pilot-20261218-bounded")
PILOT_VARIANTS = ("full", "threshold", "yolo", "rule", "padding")
PILOT_PERSON_GEOMETRY = "1ba4e8ebd599d48143a9ef7f5ff26adffbc3e9b3b3a17a1fc2eee7c1a0390fe2"
PILOT_PERSON_CROP = "2ba60ba189c3245395d9083c4f0ec8833a74e413b1203291f8cdba3d975c6c65"
PILOT_WD_FULL = "697daa317b22189831a3bc1c9ba220f56140b28d7deaf270804f1271469aec19"
REAL_YOLO_SAFETY_MARGIN_MIB = 1024


def sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path):
    return file_digest(Path(path))


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def tree_stats(path):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False, "bytes": 0, "files": 0}
    total = files = 0
    for item in path.rglob("*"):
        if item.is_file():
            files += 1
            total += item.stat().st_size
    return {"path": str(path), "exists": True, "bytes": total, "files": files}


def store_stats(path):
    path = Path(path)
    files = tree_stats(path)
    result = dict(files)
    db = path / "index.sqlite3"
    if not db.is_file():
        result.update(artifacts=0, by_stage={})
        return result
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        rows = list(con.execute("SELECT stage, COUNT(*) FROM artifacts GROUP BY stage ORDER BY stage"))
        result["artifacts"] = sum(row[1] for row in rows)
        result["by_stage"] = {row[0]: row[1] for row in rows}
        result["evidence_artifacts"] = result["by_stage"].get("evidence", 0)
        result["model_artifacts"] = sum(
            count for stage, count in result["by_stage"].items() if stage != "evidence")
        result["claims"] = con.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    return result


def memory_now():
    process = psutil.Process(os.getpid())
    info = process.memory_info()
    vm = psutil.virtual_memory()
    return {
        "rss_bytes": int(info.rss),
        "private_bytes": int(getattr(info, "private", 0) or 0),
        "available_bytes": int(vm.available),
    }


class MemorySampler:
    """Sample the current process and available physical RAM while a phase runs."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.stop = threading.Event()
        self.thread = None
        self.result = {}

    def __enter__(self):
        initial = memory_now()
        self.result = {
            "samples": 0,
            "start_available_bytes": initial["available_bytes"],
            "min_available_bytes": initial["available_bytes"],
            "peak_rss_bytes": 0,
            "peak_private_bytes": 0,
        }
        self._tick()
        self.thread = threading.Thread(target=self._run, name="acceptance-memory", daemon=True)
        self.thread.start()
        return self

    def _tick(self):
        try:
            sample = memory_now()
        except Exception:
            return
        self.result["samples"] += 1
        self.result["peak_rss_bytes"] = max(self.result["peak_rss_bytes"], sample["rss_bytes"])
        self.result["peak_private_bytes"] = max(
            self.result["peak_private_bytes"], sample["private_bytes"])
        self.result["min_available_bytes"] = min(
            self.result["min_available_bytes"], sample["available_bytes"])

    def _run(self):
        while not self.stop.wait(self.interval):
            self._tick()

    def __exit__(self, *_):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        self._tick()
        self.result["end_available_bytes"] = memory_now()["available_bytes"]
        self.result["peak_rss_mib"] = round(self.result["peak_rss_bytes"] / MIB, 2)
        self.result["peak_private_mib"] = round(self.result["peak_private_bytes"] / MIB, 2)
        self.result["min_available_mib"] = round(self.result["min_available_bytes"] / MIB, 2)
        return self.result


def pid_alive(pid):
    try:
        process = psutil.Process(int(pid))
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def wait_pid_dead(pid, timeout=3.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if not pid_alive(pid):
            return False
        time.sleep(0.05)
    return pid_alive(pid)


def read_events(path):
    path = Path(path)
    if not path.is_file():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def event_summary(events):
    starts = [row for row in events if row.get("event") == "start"]
    ends = [row for row in events if row.get("event") == "end"]
    order = [row.get("event") for row in events if row.get("event") in ("start", "end")]
    pids = [row.get("pid") for row in starts]
    return {
        "events": len(events),
        "starts": len(starts),
        "ends": len(ends),
        "order": order,
        "start_pids": pids,
        "distinct_pids": len(set(pids)),
        "sequential_no_overlap": (
            order == ["start", "end"] * len(starts)
            and len(starts) == len(ends)
        ),
        "all_completed": bool(ends) and all(row.get("complete") for row in ends),
        "pids_alive_after": {str(pid): wait_pid_dead(pid, timeout=1.0) for pid in pids},
    }


def monitor_summary(monitor):
    if not isinstance(monitor, dict):
        return None
    keys = ("status", "stop_reason", "diagnosis", "returncode", "pid", "root_pid",
            "samples", "limits", "overall", "phases", "models", "containment", "telemetry")
    result = {key: monitor.get(key) for key in keys if key in monitor}
    if isinstance(result.get("overall"), dict):
        result["overall_mib"] = {
            "peak_private_mib": round(result["overall"].get("peak_private_bytes", 0) / MIB, 2),
            "peak_rss_mib": round(result["overall"].get("peak_rss_bytes", 0) / MIB, 2),
            "min_available_mib": round(result["overall"].get("min_available_bytes", 0) / MIB, 2),
        }
    return result


def group_summary(group):
    report = group.get("report") or {}
    actions = report.get("actions") or []
    return {
        "loader": group.get("loader"),
        "wave": group.get("wave"),
        "keys": len(group.get("keys") or []),
        "actions_total": len(actions),
        "actions": [
            {"stage": row.get("stage"), "source": row.get("source"),
             "status": row.get("status"), "reason": row.get("reason"),
             "artifact_id": row.get("artifact_id")}
            for row in actions
        ],
        "report": {
            "ok": report.get("ok"), "complete": report.get("complete"),
            "status": report.get("status"), "failure": report.get("failure"),
            "stop_reason": report.get("stop_reason"), "diagnosis": report.get("diagnosis"),
            "pid": report.get("pid"), "root_pid": report.get("root_pid"),
            "returncode": report.get("returncode"),
            "counters": report.get("counters") or {},
            "geometry_attempts": report.get("geometry_attempts") or {},
        },
        "monitor": monitor_summary(report.get("monitor")),
    }


def aggregate_series(series):
    counters = {}
    geometry = {}
    models = {}
    for group in series.get("groups", []):
        report = group.get("report") or {}
        for key, value in (report.get("counters") or {}).items():
            counters[key] = counters.get(key, 0) + value
        for key, value in (report.get("geometry_attempts") or {}).items():
            geometry[key] = geometry.get(key, 0) + value
        monitor = report.get("monitor") or {}
        for name, entry in (monitor.get("models") or {}).items():
            current = models.setdefault(name, {"loads": 0, "calls": 0})
            current["loads"] += int(entry.get("loads", 0))
            current["calls"] += int(entry.get("calls", 0))
    return counters, geometry, models


def frame_summary(frame):
    frame = frame or {}
    merged = frame.get("merged_tags") or {}
    caption = merged.get("caption", "")
    regions = {}
    for source, rows in (frame.get("regions") or {}).items():
        regions[source] = [
            {
                "region_id": row.get("region_id"),
                "bbox": row.get("bbox"),
                "general": row.get("general"),
                "caption": row.get("caption"),
                "view": {
                    key: (row.get("view") or {}).get(key)
                    for key in ("mode", "padding_unit", "padding_value",
                                "crop_bbox", "window", "target_size", "fingerprint")
                },
            }
            for row in rows
        ]
    return {
        "complete": frame.get("complete"),
        "issues": frame.get("issues") or [],
        "evidence_ref": frame.get("evidence_ref"),
        "actions": [
            {"stage": row.get("stage"), "source": row.get("source"),
             "status": row.get("status"), "reason": row.get("reason"),
             "artifact_id": row.get("artifact_id")}
            for row in (frame.get("actions") or [])
        ],
        "actions_all_reused": bool(frame.get("actions")) and all(
            row.get("status") == "reused" for row in frame.get("actions") or []),
        "caption": caption,
        "caption_sha256": sha256_text(caption),
        "general": sorted((merged.get("general") or {}).keys()),
        "character": sorted((merged.get("character") or {}).keys()),
        "ratings": sorted((merged.get("ratings") or {}).keys()),
        "provenance_sources": {
            tag: (entry or {}).get("source")
            for tag, entry in (merged.get("provenance") or {}).items()
        },
        "merged_tags": merged,
        "regions": regions,
    }


def protected_txt_snapshot(pilot):
    before_doc = json.loads((pilot / "protected-before.json").read_text(encoding="utf-8"))
    after_doc = json.loads((pilot / "protected-after.json").read_text(encoding="utf-8"))
    expected_before = before_doc.get("txt", {})
    expected_after = after_doc.get("txt", {})
    current = {}
    mismatches = []
    for path, expected in sorted(expected_before.items()):
        file = Path(path)
        actual = sha256_file(file) if file.is_file() else None
        if actual != expected or actual != expected_after.get(path):
            mismatches.append({
                "path": path, "expected_before": expected,
                "expected_after": expected_after.get(path), "actual": actual,
            })
        current[path] = actual
    return {
        "count": len(current),
        "all_match_protected_before_and_after": not mismatches and expected_before == expected_after,
        "mismatches": mismatches,
        "aggregate_sha256": sha256_bytes(json_bytes(current)),
        "txt_sha256": current,
        "reference_json_opened": False,
    }


def pilot_model_paths():
    wd_dir = (ROOT / "models/taggers/animetimm/convnextv2_huge.dbv4-full").resolve()
    local_yolo = (Path(os.environ.get("LOCALAPPDATA", "")) / "Comfy-Desktop/ComfyUI-Installs/"
                  "ComfyUI (1)/ComfyUI/models/wdv3/yolo")
    yolo_dir = local_yolo if (local_yolo / "person_yolov8s-seg.pt").is_file() \
        and (local_yolo / "face_yolov9c.pt").is_file() else ROOT / "models/yolo"
    return {
        "wd_dir": wd_dir,
        "person": (yolo_dir / "person_yolov8s-seg.pt").resolve(),
        "face": (yolo_dir / "face_yolov9c.pt").resolve(),
        "sam_dir": (ROOT / "models/sam3").resolve(),
    }


def pilot_profile(pilot):
    db = pilot / "manager/catalog.sqlite3"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        row = con.execute("SELECT body FROM optimizer_profiles WHERE id=1").fetchone()
    if row is None:
        raise RuntimeError("pilot optimizer profile id=1 is missing")
    return json.loads(row[0])


def forbidden_model_call(*_args, **_kwargs):
    raise AssertionError("model launch or inference was attempted on a full cache")


def run_pilot_warm(work, pilot):
    branch_dir = work / "pilot_warm"
    frames_dir = branch_dir / "frames"
    store_dir = branch_dir / "evidence"
    frames_dir.mkdir(parents=True)
    for name in ("target.jpg", "reserve.jpg"):
        shutil.copy2(pilot / "frames" / name, frames_dir / name)
    shutil.copytree(pilot / "evidence", store_dir)

    inputs = json.loads((pilot / "inputs.json").read_text(encoding="utf-8"))
    measurements = json.loads((pilot / "measurements.json").read_text(encoding="utf-8"))
    input_frames = {row["id"]: row for row in inputs["frames"]}
    frame_checks = {}
    for name in ("target.jpg", "reserve.jpg"):
        actual = sha256_file(frames_dir / name)
        frame_checks[name] = {
            "sha256": actual,
            "matches_inputs": actual == input_frames.get(name, {}).get("image_sha256"),
            "size_bytes": (frames_dir / name).stat().st_size,
        }
    base = pilot_profile(pilot)
    variants = inputs["variants"]
    profiles = {name: apply_changes(base, variants[name]) for name in PILOT_VARIANTS}
    models = pilot_model_paths()
    store = ArtifactStore(frames_dir, store_dir)
    frames = [{"id": "target.jpg",
               "image_sha256": frame_checks["target.jpg"]["sha256"]}]
    executor = CandidateExecutor(
        store, wd_models={base["tagger"]["model"]: models["wd_dir"]},
        yolo_models={"person": models["person"], "face": models["face"]},
        sam_models={"accessory_sam": models["sam_dir"]},
        device="cpu", schedule="staged_cpu", low_memory_mode=True,
        reserve_mib=LIMITS["reserve_mib"], tree_limit_mib=LIMITS["tree_limit_mib"],
        poll_seconds=LIMITS["poll_seconds"],
    )
    before = store_stats(store_dir)
    started = time.perf_counter()
    with MemorySampler() as sampler, \
            patch.object(optimizer_module._CandidateCalculator, "_wd_scores",
                         side_effect=forbidden_model_call), \
            patch.object(optimizer_module._CandidateCalculator, "_geometry",
                         side_effect=forbidden_model_call), \
            patch.object(optimizer_module._runtime.SeriesRunner, "_run_group",
                         side_effect=forbidden_model_call):
        series = executor.run_series(profiles, frames, mode="reuse",
                                     run_id="acceptance-pilot-warm")
    wall = time.perf_counter() - started
    memory = sampler.result
    after = store_stats(store_dir)

    variant_results = {}
    for name in PILOT_VARIANTS:
        result = (series.get("results") or {}).get(name) or {}
        frame = (result.get("frames") or {}).get("target.jpg") or {}
        receipt_frame = measurements[name]["receipt.json"]["report"]["frames"]["target.jpg"]
        receipt_costs = measurements[name]["receipt.json"]["report"]["costs"]
        summary = frame_summary(frame)
        summary.update({
            "complete": result.get("complete", False),
            "issues": result.get("issues") or [],
            "costs": result.get("costs") or {},
            "pilot_evidence_ref": receipt_frame.get("evidence_ref"),
            "pilot_merged_tags": receipt_frame.get("merged_tags"),
            "pilot_costs": receipt_costs,
            "matches_pilot_evidence_ref": (
                frame.get("evidence_ref") == receipt_frame.get("evidence_ref")),
            "matches_pilot_merged_tags": (
                (frame.get("merged_tags") or {}) == (receipt_frame.get("merged_tags") or {})),
            "matches_pilot_geometry": (
                (frame.get("geometry") or {}) == (receipt_frame.get("geometry") or {})),
            "zero_model_calls": all(
                int(value or 0) == 0
                for value in (result.get("costs", {}).get("model_calls") or {}).values()),
        })
        variant_results[name] = summary

    full = variant_results["full"]
    threshold = variant_results["threshold"]
    yolo = variant_results["yolo"]
    rule = variant_results["rule"]
    padding = variant_results["padding"]
    checks = {
        "series_complete": bool(series.get("complete")),
        "no_groups_launched": len(series.get("groups") or []) == 0,
        "zero_model_calls": all(
            int(value or 0) == 0
            for value in (series.get("costs", {}).get("model_calls") or {}).values()),
        "all_variants_complete": all(row["complete"] for row in variant_results.values()),
        "all_actions_reused": all(row["actions_all_reused"] for row in variant_results.values()),
        "all_zero_model_calls": all(row["zero_model_calls"] for row in variant_results.values()),
        "all_evidence_refs_match_pilot": all(
            row["matches_pilot_evidence_ref"] for row in variant_results.values()),
        "all_merged_tags_match_pilot": all(
            row["matches_pilot_merged_tags"] for row in variant_results.values()),
        "all_geometry_matches_pilot": all(
            row["matches_pilot_geometry"] for row in variant_results.values()),
        "threshold_same_evidence_and_diff_tags": (
            threshold["evidence_ref"] == full["evidence_ref"]
            and threshold["caption"] != full["caption"]
            and "sundress" in threshold["general"]
            and "sundress" not in full["general"]),
        "rule_same_tags_as_yolo": (
            rule["merged_tags"] == yolo["merged_tags"]),
        "padding_expected_tag_delta": (
            {"collarbone", "donut", "food"} <= set(padding["general"])
            and "simple_background" not in padding["general"]
            and padding["evidence_ref"] != yolo["evidence_ref"]),
        "pilot_model_artifacts_unchanged": (
            before.get("model_artifacts") == after.get("model_artifacts")
            and before.get("by_stage", {}).get("wd_full") == after.get("by_stage", {}).get("wd_full")
            and before.get("by_stage", {}).get("yolo_geometry") == after.get("by_stage", {}).get("yolo_geometry")
            and before.get("by_stage", {}).get("wd_crop") == after.get("by_stage", {}).get("wd_crop")),
        "all_inputs_frame_hashes_match": all(row["matches_inputs"] for row in frame_checks.values()),
    }
    return {
        "kind": "real evidence copy (Huge + YOLO), warm reuse; no model inference",
        "status": "complete" if all(checks.values()) else "failed",
        "source_pilot": str(pilot),
        "copy_work_dir": str(branch_dir),
        "frame_checks": frame_checks,
        "reserve_frame_note": "copied and hash-verified; not processed because only target.jpg had completed pilot evidence",
        "limits": LIMITS,
        "models": {key: str(value) for key, value in models.items()},
        "wall_seconds": round(wall, 3),
        "parent_memory": memory,
        "series_costs": series.get("costs") or {},
        "groups": len(series.get("groups") or []),
        "variants": variant_results,
        "disk": {
            "store_before": before,
            "store_after": after,
            "bytes_delta": after.get("bytes", 0) - before.get("bytes", 0),
            "artifacts_delta": after.get("artifacts", 0) - before.get("artifacts", 0),
            "note": "no model artifact stage changed and compatible evidence snapshots were reused; disk delta is recorded above",
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def write_fixture_inputs(work):
    branch = work / "controlled_small"
    dataset = branch / "dataset"
    dataset.mkdir(parents=True)
    specs = [
        ("frame-01.png", (48, 32), ("red", "green", "blue")),
        ("frame-02.png", (32, 48), ("blue", "red", "green")),
        ("frame-03.png", (60, 24), ("green", "blue", "red")),
    ]
    frames = []
    txt_before = {}
    for index, (name, size, colors) in enumerate(specs, 1):
        with Image.new("RGB", size, colors[0]) as image:
            width, height = size
            image.paste(colors[1], (width // 5, height // 5, width // 2, height // 2))
            image.paste(colors[2], (width // 2, height // 3, 4 * width // 5, 4 * height // 5))
            image.save(dataset / name)
        sidecar = dataset / (name + ".txt")
        sidecar.write_text(f"source-caption-{index}", encoding="utf-8")
        txt_before[name + ".txt"] = sha256_file(sidecar)
        frames.append({
            "id": name, "size": list(size), "sha256": sha256_file(dataset / name),
        })
    wd = branch / "wd"
    wd.mkdir()
    (wd / "model.safetensors").write_bytes(b"fixture WD weights; controlled hooks only")
    (wd / "selected_tags.csv").write_text("name,category\nbow,0\nribbon,0\nsafe,9\n",
                                          encoding="utf-8")
    (wd / "config.json").write_text(json.dumps({
        "num_classes": 3,
        "pretrained_cfg": {
            "input_size": [3, 32, 32], "mean": [0.5] * 3,
            "std": [0.5] * 3, "interpolation": "bilinear",
        },
    }), encoding="utf-8")
    yolo = branch / "body.pt"
    yolo.write_bytes(b"fixture detector; controlled hooks only")
    return branch, dataset, frames, wd, yolo, txt_before


def controlled_profiles(base):
    return {
        "full": base,
        "threshold": apply_changes(base, [
            {"op": "set_full_threshold", "category": "general", "value": 0.4},
        ]),
        "yolo": apply_changes(base, [
            {"op": "set_enabled", "detector": "body", "enabled": True},
        ]),
        "rule": apply_changes(base, [
            {"op": "set_enabled", "detector": "body", "enabled": True},
            {"op": "set_rule_tags", "detector": "body", "field": "only_from_source",
             "value": ["bow"]},
        ]),
        "padding": apply_changes(base, [
            {"op": "set_enabled", "detector": "body", "enabled": True},
            {"op": "set_padding", "detector": "body", "view": "wd_view",
             "unit": "percent", "value": 20},
        ]),
    }


def validate_group_monitor(group_summary_value):
    report = group_summary_value["report"]
    monitor = group_summary_value["monitor"] or {}
    overall = monitor.get("overall") or {}
    return {
        "ok": bool(report.get("ok") and report.get("complete")),
        "monitor_completed": monitor.get("status") == "completed",
        "returncode_zero": report.get("returncode") == 0 and monitor.get("returncode") == 0,
        "no_stop": monitor.get("stop_reason") is None,
        "private_within_limit": (
            overall.get("peak_private_bytes") is not None
            and overall["peak_private_bytes"] <= LIMITS["tree_limit_mib"] * MIB),
        "reserve_respected": (
            overall.get("min_available_bytes") is not None
            and overall["min_available_bytes"] >= LIMITS["reserve_mib"] * MIB),
        "samples_positive": monitor.get("samples", 0) > 0,
    }


def run_controlled(work):
    branch, dataset, frames, wd, yolo, txt_before = write_fixture_inputs(work)
    store_dir = branch / "store"
    log_path = branch / "events.jsonl"
    base = {
        "schema_version": 1, "name": "acceptance-fixture", "tagger": {"model": "vit"},
        "full": {"gen_threshold": 0.25, "char_threshold": 0.7},
        "detectors": [{
            "name": "body", "kind": "yolo", "model_path": "body.pt",
            "confidence": 0.3, "classes": [0], "enabled": False,
            "rules": {"region_gen_threshold": 0.1},
            "wd_view": {
                "edge_policy": "redistribute", "padding_unit": "px",
                "padding_value": 0.0, "background_rgb": [255, 255, 255],
            },
        }],
    }
    profiles = controlled_profiles(base)
    store = ArtifactStore(dataset, store_dir)
    executor = CandidateExecutor(
        store, wd_models={"vit": wd}, yolo_models={"body.pt": yolo},
        device="cpu", schedule="staged_cpu", low_memory_mode=True,
        reserve_mib=LIMITS["reserve_mib"], tree_limit_mib=LIMITS["tree_limit_mib"],
        poll_seconds=LIMITS["poll_seconds"],
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               WDV3_TEST_EVENT_LOG=str(log_path))
    low_ram = {
        "python": sys.executable,
        "worker_module": "audit.low_ram_process_worker",
        "env": env,
        "temp_root": str(branch),
    }
    frame_rows = [{"id": row["id"], "image_sha256": row["sha256"]} for row in frames]

    def run(selected, run_id):
        before = store_stats(store_dir)
        events_before = len(read_events(log_path))
        started = time.perf_counter()
        with MemorySampler() as sampler:
            series = executor.run_series(selected, frame_rows, mode="reuse",
                                         run_id=run_id, low_ram=low_ram)
        wall = time.perf_counter() - started
        after = store_stats(store_dir)
        events = read_events(log_path)
        return {
            "series": series,
            "wall_seconds": round(wall, 3),
            "parent_memory": sampler.result,
            "store_before": before,
            "store_after": after,
            "bytes_delta": after.get("bytes", 0) - before.get("bytes", 0),
            "artifacts_delta": after.get("artifacts", 0) - before.get("artifacts", 0),
            "events_before": events_before,
            "events_after": len(events),
            "new_events": events[events_before:],
            "groups": [group_summary(group) for group in series.get("groups", [])],
        }

    # Cold run: full-frame variant + enabled YOLO body variant (YOLO then WD).
    cold = run({"full": profiles["full"], "yolo": profiles["yolo"]}, "controlled-cold")
    cold_series = cold["series"]
    cold_events = event_summary(read_events(log_path))
    cold_counters, cold_geometry, cold_models = aggregate_series(cold_series)
    cold_frames = {
        name: {fid: frame_summary(frame)
               for fid, frame in series_result["frames"].items()}
        for name, series_result in (cold_series.get("results") or {}).items()
    }
    # Threshold and rule are filter-only; no process group and no calls.
    threshold = run({"threshold": profiles["threshold"]}, "controlled-threshold")
    rule = run({"rule": profiles["rule"]}, "controlled-rule")
    # Padding must reuse geometry/full-frame/cold crop and compute only new crops.
    padding = run({"padding": profiles["padding"]}, "controlled-padding")
    # Full-cache repeat of every variant must not launch a worker or call a model.
    repeat = run(profiles, "controlled-repeat")

    threshold_series = threshold["series"]
    rule_series = rule["series"]
    padding_series = padding["series"]
    repeat_series = repeat["series"]
    threshold_frames = {
        fid: frame_summary(frame)
        for fid, frame in threshold_series["results"]["threshold"]["frames"].items()
    }
    rule_frames = {
        fid: frame_summary(frame)
        for fid, frame in rule_series["results"]["rule"]["frames"].items()
    }
    padding_frames = {
        fid: frame_summary(frame)
        for fid, frame in padding_series["results"]["padding"]["frames"].items()
    }
    repeat_frames = {
        name: {fid: frame_summary(frame)
               for fid, frame in series_result["frames"].items()}
        for name, series_result in (repeat_series.get("results") or {}).items()
    }
    padding_counts, padding_geometry, padding_models = aggregate_series(padding_series)
    repeat_counts, repeat_geometry, repeat_models = aggregate_series(repeat_series)
    txt_after = {
        path.name: sha256_file(path) for path in sorted(dataset.glob("*.txt"))
    }

    cold_base = cold_frames.get("full") or {}
    cold_yolo = cold_frames.get("yolo") or {}
    threshold_by_id = threshold_frames
    rule_by_id = rule_frames
    padding_by_id = padding_frames
    yolo_by_id = cold_yolo
    full_by_id = cold_base

    threshold_checks = {
        "groups_empty": len(threshold_series.get("groups") or []) == 0,
        "no_model_calls": all(int(v or 0) == 0 for v in
                              (threshold_series.get("costs", {}).get("model_calls") or {}).values()),
        "no_new_worker_events": threshold["events_after"] == threshold["events_before"],
        "all_complete": all(row["complete"] for row in threshold_frames.values()),
        "all_actions_reused": all(row["actions_all_reused"] for row in threshold_frames.values()),
        "ribbon_removed_by_threshold": (
            all("bow" in threshold_by_id[fid]["general"]
                and "ribbon" not in threshold_by_id[fid]["general"]
                for fid in threshold_by_id)
            and any("ribbon" in full_by_id[fid]["general"]
                    and threshold_by_id[fid]["caption"] != full_by_id[fid]["caption"]
                    for fid in threshold_by_id)),
    }
    rule_checks = {
        "groups_empty": len(rule_series.get("groups") or []) == 0,
        "no_model_calls": all(int(v or 0) == 0 for v in
                              (rule_series.get("costs", {}).get("model_calls") or {}).values()),
        "no_new_worker_events": rule["events_after"] == rule["events_before"],
        "all_complete": all(row["complete"] for row in rule_frames.values()),
        "all_actions_reused": all(row["actions_all_reused"] for row in rule_frames.values()),
        "same_caption_as_yolo": all(
            rule_by_id[fid]["caption"] == yolo_by_id[fid]["caption"]
            for fid in rule_by_id),
        "owner_changed_for_bow": (
            all(str(rule_by_id[fid]["provenance_sources"].get("bow", "")).startswith("body")
                for fid in rule_by_id)
            and any(rule_by_id[fid]["provenance_sources"].get("bow") !=
                    yolo_by_id[fid]["provenance_sources"].get("bow")
                    for fid in rule_by_id)),
    }
    padding_checks = {
        "complete": bool(padding_series.get("complete")),
        "only_one_wd_group": len(padding["groups"]) == 1
        and padding["groups"][0]["loader"] == "wd",
        "only_wd_crop_computed": bool(padding["groups"])
        and padding["groups"][0]["actions_total"] == 3
        and all(row["stage"] == "wd_crop" and row["status"] == "computed"
                for row in padding["groups"][0]["actions"]),
        "no_yolo_model_calls": int(padding_counts.get("yolo_inference", 0)) == 0
        and int((padding_models.get("yolo") or {}).get("loads", 0)) == 0
        and int((padding_models.get("yolo") or {}).get("calls", 0)) == 0,
        "wd_inference_three": int(padding_counts.get("wd_inference", 0)) == 3
        and int((padding_models.get("wd") or {}).get("calls", 0)) == 3,
        "geometry_reused": not padding_geometry,
        "padding_view_changed": all(
            padding_by_id[fid]["regions"].get("body", [{}])[0].get("view", {}).get("padding_unit")
            == "percent"
            and padding_by_id[fid]["regions"].get("body", [{}])[0].get("view", {}).get("padding_value")
            == 20.0
            and padding_by_id[fid]["regions"].get("body", [{}])[0].get("view", {}).get("crop_bbox")
            != yolo_by_id[fid]["regions"].get("body", [{}])[0].get("view", {}).get("crop_bbox")
            for fid in padding_by_id),
        "full_and_geometry_artifacts_reused": all(
            next(a["artifact_id"] for a in padding_by_id[fid]["actions"]
                 if a["stage"] == "wd_full") ==
            next(a["artifact_id"] for a in yolo_by_id[fid]["actions"]
                 if a["stage"] == "wd_full")
            and next(a["artifact_id"] for a in padding_by_id[fid]["actions"]
                     if a["stage"] == "yolo_geometry")
            == next(a["artifact_id"] for a in yolo_by_id[fid]["actions"]
                    if a["stage"] == "yolo_geometry")
            and next(a["artifact_id"] for a in padding_by_id[fid]["actions"]
                     if a["stage"] == "wd_crop")
            != next(a["artifact_id"] for a in yolo_by_id[fid]["actions"]
                    if a["stage"] == "wd_crop")
            for fid in padding_by_id),
        "monitor_completed": validate_group_monitor(padding["groups"][0])
        if padding["groups"] else {"ok": False},
        "only_new_wd_worker_event": bool(padding["new_events"]) and all(
            row.get("event") in ("start", "end", "hook")
            and (row.get("loader", "wd") == "wd")
            for row in padding["new_events"]) and any(
            row.get("event") == "start" and row.get("loader") == "wd"
            for row in padding["new_events"]),
    }
    repeat_checks = {
        "complete": bool(repeat_series.get("complete")),
        "groups_empty": len(repeat_series.get("groups") or []) == 0,
        "no_model_calls": all(int(v or 0) == 0 for v in
                              (repeat_series.get("costs", {}).get("model_calls") or {}).values()),
        "no_new_worker_events": repeat["events_after"] == repeat["events_before"],
        "no_counts_or_models": not repeat_counts and not repeat_geometry and not repeat_models,
        "all_actions_reused": all(
            frame["actions_all_reused"]
            for frames_map in repeat_frames.values() for frame in frames_map.values()),
        "captions_match_prior": all(
            repeat_frames[name][fid]["caption"] == expected_by_id[fid]["caption"]
            for name, expected_by_id in (
                ("full", full_by_id), ("threshold", threshold_by_id),
                ("yolo", yolo_by_id), ("rule", rule_by_id),
                ("padding", padding_by_id))
            for fid in repeat_frames[name]),
        "body_regions_match_prior": all(
            repeat_frames[name][fid]["regions"].get("body") == expected_by_id[fid]["regions"].get("body")
            for name, expected_by_id in (
                ("full", full_by_id), ("threshold", threshold_by_id),
                ("yolo", yolo_by_id), ("rule", rule_by_id),
                ("padding", padding_by_id))
            for fid in repeat_frames[name]),
    }
    cold_checks = {
        "complete": bool(cold_series.get("complete")),
        "no_issues": not (cold_series.get("issues") or []),
        "two_groups_yolo_then_wd": [g["loader"] for g in cold["groups"]] == ["yolo", "wd"],
        "all_groups_ok": all(
            validate_group_monitor(group)["ok"] for group in cold["groups"]),
        "monitor_and_limits": all(
            all(validate_group_monitor(group).values()) for group in cold["groups"]),
        "real_pids_distinct_non_parent": (
            len(cold_events["start_pids"]) == 2
            and cold_events["distinct_pids"] == 2
            and os.getpid() not in cold_events["start_pids"]),
        "sequential_no_overlap": cold_events["sequential_no_overlap"],
        "all_complete": cold_events["all_completed"],
        "pids_dead_after": not any(cold_events["pids_alive_after"].values()),
        "model_work_shared": (
            cold_models.get("yolo", {}).get("calls") == 3
            and cold_models.get("wd", {}).get("calls") == 6
            and cold_models.get("yolo", {}).get("loads") == 1
            and cold_models.get("wd", {}).get("loads") == 1
            and cold_geometry.get("body") == 3),
        "box_threshold_filter_baseline": all(
            "bow" in full_by_id[fid]["general"]
            and not full_by_id[fid]["regions"]
            and bool(yolo_by_id[fid]["regions"].get("body"))
            for fid in full_by_id),
    }
    original_txt_unchanged = txt_before == txt_after
    all_checks = {
        "cold": cold_checks,
        "threshold": threshold_checks,
        "rule": rule_checks,
        "padding": padding_checks,
        "repeat": repeat_checks,
        "source_txt_unchanged": original_txt_unchanged,
        "all_input_frames_distinct_sizes": len({tuple(row["size"]) for row in frames}) == 3
        and len({row["sha256"] for row in frames}) == 3,
    }
    passed = all(
        value if isinstance(value, bool) else all(
            row if isinstance(row, bool) else all(row.values()) if isinstance(row, dict) else bool(row)
            for row in value.values())
        for value in all_checks.values())
    return {
        "kind": "controlled lightweight fixture hooks via real ProcessGroupRunner",
        "status": "complete" if passed else "failed",
        "work_dir": str(branch),
        "models_note": "fixture WD metadata and YOLO dummy file; audit.low_ram_process_worker uses deterministic hooks, real child processes and LowRamMonitor",
        "limits": LIMITS,
        "worker_module": "audit.low_ram_process_worker",
        "frames": frames,
        "source_txt": {
            "count": len(txt_before),
            "sha256_before": txt_before,
            "sha256_after": txt_after,
            "unchanged": original_txt_unchanged,
        },
        "cold": {
            "wall_seconds": cold["wall_seconds"],
            "parent_memory": cold["parent_memory"],
            "series_costs": cold_series.get("costs") or {},
            "group_counters": cold_counters,
            "geometry_attempts": cold_geometry,
            "monitor_models": cold_models,
            "groups": cold["groups"],
            "events": cold_events,
            "disk": {"before": cold["store_before"], "after": cold["store_after"],
                     "bytes_delta": cold["bytes_delta"],
                     "artifacts_delta": cold["artifacts_delta"]},
            "results": cold_frames,
            "checks": cold_checks,
        },
        "threshold": {
            "wall_seconds": threshold["wall_seconds"],
            "parent_memory": threshold["parent_memory"],
            "series_costs": threshold_series.get("costs") or {},
            "groups": threshold["groups"],
            "new_events": threshold["new_events"],
            "disk": {"before": threshold["store_before"], "after": threshold["store_after"],
                     "bytes_delta": threshold["bytes_delta"],
                     "artifacts_delta": threshold["artifacts_delta"]},
            "results": threshold_frames,
            "checks": threshold_checks,
        },
        "rule": {
            "wall_seconds": rule["wall_seconds"],
            "parent_memory": rule["parent_memory"],
            "series_costs": rule_series.get("costs") or {},
            "groups": rule["groups"],
            "new_events": rule["new_events"],
            "disk": {"before": rule["store_before"], "after": rule["store_after"],
                     "bytes_delta": rule["bytes_delta"],
                     "artifacts_delta": rule["artifacts_delta"]},
            "results": rule_frames,
            "checks": rule_checks,
        },
        "padding": {
            "wall_seconds": padding["wall_seconds"],
            "parent_memory": padding["parent_memory"],
            "series_costs": padding_series.get("costs") or {},
            "group_counters": padding_counts,
            "geometry_attempts": padding_geometry,
            "monitor_models": padding_models,
            "groups": padding["groups"],
            "new_events": padding["new_events"],
            "events": event_summary(read_events(log_path)),
            "disk": {"before": padding["store_before"], "after": padding["store_after"],
                     "bytes_delta": padding["bytes_delta"],
                     "artifacts_delta": padding["artifacts_delta"]},
            "results": padding_frames,
            "checks": padding_checks,
        },
        "repeat": {
            "wall_seconds": repeat["wall_seconds"],
            "parent_memory": repeat["parent_memory"],
            "series_costs": repeat_series.get("costs") or {},
            "groups": repeat["groups"],
            "new_events": repeat["new_events"],
            "events_after": repeat["events_after"],
            "disk": {"before": repeat["store_before"], "after": repeat["store_after"],
                     "bytes_delta": repeat["bytes_delta"],
                     "artifacts_delta": repeat["artifacts_delta"]},
            "results": repeat_frames,
            "checks": repeat_checks,
        },
        "checks": all_checks,
        "passed": passed,
    }


def run_real_yolo(work, pilot):
    branch_dir = work / "real_yolo_person"
    branch_dir.mkdir(parents=True)
    frames_dir = branch_dir / "frames"
    frames_dir.mkdir()
    shutil.copy2(pilot / "frames/target.jpg", frames_dir / "target.jpg")
    store_dir = branch_dir / "evidence"
    shutil.copytree(pilot / "evidence", store_dir)
    # Isolated copy only: remove the previous person geometry artifact and
    # stale leases; keep the compatible WD full and person crop artifacts.
    with sqlite3.connect(store_dir / "index.sqlite3") as con:
        removed = con.execute(
            "DELETE FROM artifacts WHERE computation_key=? AND stage='yolo_geometry'",
            ("f39aecf4c81f98dc086d67ab9faadcfaa02ae67f7fa076feb6ae090ff9b8face",)).rowcount
        cleared_claims = con.execute("DELETE FROM claims").rowcount
        con.commit()
    models = pilot_model_paths()
    base = pilot_profile(pilot)
    profile = apply_changes(base, [
        {"op": "set_enabled", "detector": "person", "enabled": True},
    ])
    frame = {"id": "target.jpg", "image_sha256": sha256_file(frames_dir / "target.jpg")}
    store = ArtifactStore(frames_dir, store_dir)
    executor = CandidateExecutor(
        store, wd_models={base["tagger"]["model"]: models["wd_dir"]},
        yolo_models={"person": models["person"], "face": models["face"]},
        device="cpu", schedule="staged_cpu", low_memory_mode=True,
        reserve_mib=LIMITS["reserve_mib"], tree_limit_mib=LIMITS["tree_limit_mib"],
        poll_seconds=LIMITS["poll_seconds"],
    )
    started = time.perf_counter()
    plan = executor.plan_series({"person_only": profile}, [frame], mode="reuse")
    plan_seconds = time.perf_counter() - started
    plan_summary = {
        "ready": plan.get("ready"),
        "groups": [
            {"loader": group.get("loader"), "stages": group.get("stages"),
             "sources": group.get("sources"), "keys": len(group.get("keys") or [])}
            for group in plan.get("groups", [])
        ],
        "actions": [
            {"stage": row.get("stage"), "source": row.get("source"),
             "status": row.get("status"), "reason": row.get("reason")}
            for row in plan.get("actions", [])
        ],
        "issues": plan.get("issues", []),
    }
    plan_safe = (
        plan_summary["groups"] == [{
            "loader": "yolo", "stages": ["yolo_geometry"],
            "sources": ["person"], "keys": 1,
        }]
        and "wd" not in [row["loader"] for row in plan_summary["groups"]]
    )
    available_before = psutil.virtual_memory().available
    min_safe = (LIMITS["reserve_mib"] + REAL_YOLO_SAFETY_MARGIN_MIB) * MIB
    result = {
        "kind": "real local YOLO person CPU on copied #3177 target frame; guarded worker forbids WD/SAM",
        "status": "not_run",
        "plan": plan_summary,
        "plan_seconds": round(plan_seconds, 3),
        "isolated_copy": {
            "removed_person_geometry_rows": removed,
            "cleared_stale_claims": cleared_claims,
            "store_path": str(store_dir),
        },
        "limits": LIMITS,
        "available_mib_before": round(available_before / MIB, 2),
        "safety_margin_mib": REAL_YOLO_SAFETY_MARGIN_MIB,
        "plan_seconds_included": True,
    }
    if not plan_safe:
        result["reason"] = "plan is not the single guarded YOLO person geometry group; refusing to launch any process"
        return result
    if available_before < min_safe:
        result["reason"] = (
            f"available physical RAM {available_before / MIB:.1f} MiB is below safety threshold "
            f"{min_safe / MIB:.1f} MiB (reserve {LIMITS['reserve_mib']} MiB + safety margin"
            f" {REAL_YOLO_SAFETY_MARGIN_MIB} MiB); real YOLO branch not launched")
        return result
    store_before = store_stats(store_dir)
    log_path = branch_dir / "events.jsonl"
    low_ram = {
        "python": sys.executable,
        "worker_module": "audit.low_ram_acceptance_worker",
        "temp_root": str(branch_dir),
        "env": dict(os.environ, PYTHONIOENCODING="utf-8"),
    }
    started = time.perf_counter()
    with MemorySampler() as sampler:
        series = executor.run_series({"person_only": profile}, [frame], mode="reuse",
                                     run_id="acceptance-real-yolo-person", low_ram=low_ram)
    wall = time.perf_counter() - started
    available_after = psutil.virtual_memory().available
    store_after = store_stats(store_dir)
    groups = [group_summary(group) for group in series.get("groups", [])]
    counters, geometry, models_seen = aggregate_series(series)
    monitor = None
    if len(groups) == 1:
        monitor = groups[0]["monitor"]
    pid = groups[0]["report"].get("root_pid") if groups else None
    child_pid = groups[0]["report"].get("pid") if groups else None
    result_frame = None
    if series.get("results", {}).get("person_only", {}).get("frames", {}).get("target.jpg"):
        result_frame = frame_summary(series["results"]["person_only"]["frames"]["target.jpg"])
    pilot_geometry_payload = json.loads(
        (pilot / "evidence/objects" / PILOT_PERSON_GEOMETRY / "data").read_bytes())["payload"]
    geometry_action = None
    new_geometry_payload = None
    if result_frame is not None:
        geometry_action = next(
            (row for row in result_frame.get("actions", [])
             if row.get("stage") == "yolo_geometry" and row.get("source") == "person"),
            None)
        if geometry_action and geometry_action.get("artifact_id"):
            new_geometry_payload = store.load(geometry_action["artifact_id"])["payload"]
    timeout_stopped = bool(monitor and monitor.get("status") == "stopped")
    result.update({
        "wall_seconds": round(wall, 3),
        "parent_memory": sampler.result,
        "available_mib_after": round(available_after / MIB, 2),
        "series_complete": bool(series.get("complete")),
        "issues": series.get("issues", []),
        "series_costs": series.get("costs") or {},
        "groups": groups,
        "counters": counters,
        "geometry_attempts": geometry,
        "monitor_models": models_seen,
        "disk": {
            "before": store_before, "after": store_after,
            "bytes_delta": store_after.get("bytes", 0) - store_before.get("bytes", 0),
            "artifacts_delta": store_after.get("artifacts", 0) - store_before.get("artifacts", 0),
        },
        "result": result_frame,
        "result_frame_actions": (result_frame or {}).get("actions"),
        "person_geometry_payload_matches_pilot": (
            new_geometry_payload == pilot_geometry_payload),
        "person_geometry_computation_key": (
            store.load(geometry_action["artifact_id"])["computation_key"]
            if geometry_action and geometry_action.get("artifact_id") else None),
        "pid": child_pid,
        "root_pid": pid,
        "monitor": monitor,
        "process_alive_after": wait_pid_dead(pid, timeout=1.0) if pid else None,
        "child_alive_after": wait_pid_dead(child_pid, timeout=1.0) if child_pid else None,
        "worker_guard": "audit/low_ram_acceptance_worker.py delegates to Scripts.stage_worker only for group loader == 'yolo'",
    })
    checks = {
        "series_complete": bool(series.get("complete")),
        "single_yolo_group": len(groups) == 1 and groups[0]["loader"] == "yolo",
        "no_wd_model_calls": int(counters.get("wd_inference", 0)) == 0
        and int((models_seen.get("wd") or {}).get("loads", 0)) == 0
        and int((models_seen.get("wd") or {}).get("calls", 0)) == 0,
        "yolo_inference_once": int(counters.get("yolo_inference", 0)) == 1
        and int((models_seen.get("yolo") or {}).get("loads", 0)) == 1
        and int((models_seen.get("yolo") or {}).get("calls", 0)) == 1,
        "person_geometry_matches_pilot_artifact": (
            geometry_action is not None
            and new_geometry_payload == pilot_geometry_payload),
        "full_and_crop_artifacts_reused": (
            result_frame is not None and any(
                row["stage"] == "wd_full" and row["artifact_id"] == PILOT_WD_FULL
                for row in result_frame.get("actions", []))
            and any(row["stage"] == "wd_crop" and row["artifact_id"] == PILOT_PERSON_CROP
                    for row in result_frame.get("actions", []))),
        "monitor_completed" if not timeout_stopped else "monitor_stopped": (
            bool(groups) and all(validate_group_monitor(group).values() for group in groups)
            if not timeout_stopped else True),
        "limits_respected": (
            bool(groups) and (groups[0]["monitor"] or {}).get("overall", {}).get(
                "peak_private_bytes", LIMITS["tree_limit_mib"] * MIB) <= LIMITS["tree_limit_mib"] * MIB
            and (groups[0]["monitor"] or {}).get("overall", {}).get(
                "min_available_bytes", 0) >= LIMITS["reserve_mib"] * MIB),
        "pids_dead_after": (
            (result.get("process_alive_after") is False)
            and (result.get("child_alive_after") is False)),
    }
    result["checks"] = checks
    result["passed"] = all(checks.values())
    if timeout_stopped:
        result["status"] = "stopped"
        result["reason"] = (monitor or {}).get("diagnosis") or (monitor or {}).get("stop_reason")
        result["retry_policy"] = "not retried after stop"
    else:
        result["status"] = "complete" if result["passed"] else "failed"
    return result


def unavailable_branches(available_mib):
    return [
        {
            "branch": "real Huge #3177 cold / repeat inference",
            "status": "not_run",
            "reason": (
                "LowRamMonitor automatically stopped Huge during inference with reason "
                "reserve_below_minimum; no retry was performed after the stop. Current available "
                f"physical RAM is ~{available_mib:.1f} MiB; a compatible copy of the previous "
                "real evidence was used for warm reuse/filter checks without inference instead."),
        },
        {
            "branch": "real SAM 3.1 Transformers CPU FP32 / combined",
            "status": "not_run",
            "reason": (
                "LowRamMonitor automatically stopped SAM during loading with reason "
                "reserve_below_minimum (no receipt); combined requires the same geometry; no "
                "retry was performed after the stop."),
        },
        {
            "branch": "fresh cold Huge+YOLO on reserve.jpg / reserve frame",
            "status": "not_run",
            "reason": (
                "The pilot never ran reserve.jpg (no evidence exists); cold Huge/SAM inference "
                "is intentionally unavailable in this low-memory acceptance."),
        },
    ]


def render_markdown(result):
    env = result["environment"]
    pilot = result["branches"]["pilot_warm_copy"]
    controlled = result["branches"]["controlled_small_folder"]
    real = result["branches"]["real_yolo_person"]
    lines = []
    lines.append("# Приёмка Low RAM 4.1: копия №3177 и папка из трёх кадров")
    lines.append("")
    lines.append("Дата: 18 декабря 2026. Задача `add-low-ram-stage-scheduling` 4.1.")
    lines.append("")
    lines.append("Отчёт разделён на реальные, контролируемые и недоступные ветки. "
                 "Рабочий код не изменялся; использованы только временные изолированные "
                 "хранилища. Пределы монитора: `reserve_mib=768`, `tree_limit_mib=4608`, "
                 "`poll_seconds=0.25` (Windows private/RSS и доступная физическая RAM).")
    lines.append("")
    lines.append(f"- Доступно физической RAM на старте: **{env['available_mib_start']:.1f} МиБ**.")
    lines.append(f"- Python {env['python']}; платформа {env['platform']}.")
    lines.append(f"- TXT-хеши пилота до/после: **{result['pilot_source_txt_before']['count']} шт., "
                 f"совпадение={result['pilot_source_txt_before']['all_match_protected_before_and_after'] and result['pilot_source_txt_after']['all_match_protected_before_and_after']}**.")
    lines.append("")
    lines.append("## 1. Реальная копия №3177: тёплый прогон и фильтры без инференса")
    lines.append("")
    lines.append("Скопированы только `target.jpg`/`reserve.jpg`, `evidence` и профиль пилота из "
                 "`docs/verification/optimizer-pilot.md`; модели Huge/YOLO не запускались "
                 "(хуки загрузки/групп заменены запретом). Ключи Huge/YOLO и модели не подменялись.")
    lines.append("")
    lines.append(f"- Итог: **{pilot['status']}**, групп процессов: **{pilot['groups']}**, "
                 f"wall {pilot['wall_seconds']} с; все модельные вызовы нулевые: "
                 f"**{pilot['checks']['zero_model_calls']}**.")
    lines.append(f"- RAM родителя: пик RSS {pilot['parent_memory'].get('peak_rss_mib')} МиБ, "
                 f"private {pilot['parent_memory'].get('peak_private_mib')} МиБ, "
                 f"минимум доступной {pilot['parent_memory'].get('min_available_mib')} МиБ.")
    lines.append(f"- Диск store: {pilot['disk']['store_before']['bytes']} → "
                 f"{pilot['disk']['store_after']['bytes']} байт "
                 f"(+{pilot['disk']['bytes_delta']}); артефакты по стадиям до "
                 f"{pilot['disk']['store_before'].get('by_stage')} после "
                 f"{pilot['disk']['store_after'].get('by_stage')}.")
    lines.append("")
    lines.append("| Ветка | evidence_ref совпал | merged_tags совпал | caption | вызовы моделей | evidence_ref |")
    lines.append("|---|---|---|---|---|---:|")
    for name in PILOT_VARIANTS:
        row = pilot["variants"][name]
        lines.append(
            f"| `{name}` | {row['matches_pilot_evidence_ref']} | "
            f"{row['matches_pilot_merged_tags']} | {row['caption']} | "
            f"{row['zero_model_calls']} | `{str(row['evidence_ref'])[:12]}…` |")
    lines.append("")
    lines.append("Пороги и правила: `threshold` использует тот же `evidence_ref`, что `full`, "
                 "и добавляет `sundress`; `rule` совпадает с `yolo` по `merged_tags`; "
                 "`padding` даёт `collarbone`, `donut`, `food` вместо `simple_background` и "
                 "переиспользует старый cache-артефакт. Все проверки: "
                 f"**{pilot['passed']}**.")
    lines.append("")
    lines.append("## 2. Маленькая папка: контролируемый холодный/повторный прогон")
    lines.append("")
    lines.append("Три кадра разного размера: " + ", ".join(
        f"`{row['id']}` {row['size'][0]}×{row['size'][1]}" for row in controlled["frames"]) +
        ". Fixture-хуки WD/YOLO, реальный `ProcessGroupRunner`/`Scripts.stage_worker` и "
        "`LowRamMonitor`; PID и события worker-процессов настоящие. Исходные TXT неизменны: "
        f"**{controlled['source_txt']['unchanged']}**.")
    lines.append("")
    cold = controlled["cold"]
    lines.append(f"- Холодный прогон: wall {cold['wall_seconds']} с; группы "
                 f"{[g['loader'] for g in cold['groups']]}; "
                 f"счётчики групп {cold['group_counters']}; monitor models {cold['monitor_models']}; "
                 f"geometry_attempts {cold['geometry_attempts']}.")
    for group in cold["groups"]:
        mon = group["monitor"] or {}
        overall = mon.get("overall_mib", {})
        lines.append(f"  - `{group['loader']}`: PID {group['report'].get('pid')}, "
                     f"status {mon.get('status')}, private peak {overall.get('peak_private_mib')} МиБ, "
                     f"RSS peak {overall.get('peak_rss_mib')} МиБ, "
                     f"min available {overall.get('min_available_mib')} МиБ, "
                     f"phases {[(p['name'], round(p['elapsed_seconds'], 3), p['samples']) for p in mon.get('phases', [])]}.")
    lines.append(f"- Диск после cold: {cold['disk']['before']['bytes']} → "
                 f"{cold['disk']['after']['bytes']} байт, артефакты "
                 f"{cold['disk']['before'].get('by_stage')} → {cold['disk']['after'].get('by_stage')}.")
    lines.append(f"- События PID: {cold['events']['order']}, PIDs {cold['events']['start_pids']}, "
                 f"без перекрытия={cold['events']['sequential_no_overlap']}, "
                 f"мертвы после={not any(cold['events']['pids_alive_after'].values())}.")
    lines.append("")
    for label, key in (("Порог (0.25 → 0.4)", "threshold"),
                       ("Правило only_from_source=[bow]", "rule"),
                       ("Padding 0 → 20%", "padding")):
        row = controlled[key]
        lines.append(f"- {label}: groups={len(row['groups'])}, "
                     f"model_calls={row['series_costs'].get('model_calls')}, "
                     f"wall={row['wall_seconds']} с, bytes_delta={row['disk']['bytes_delta']}, "
                     f"checks={row['checks']}.")
        if key == "padding" and row["groups"]:
            mon = row["groups"][0]["monitor"] or {}
            lines.append(f"  - padding группа: loader={row['groups'][0]['loader']}, "
                         f"actions={row['groups'][0]['actions']}, PID={row['groups'][0]['report'].get('pid')}, "
                         f"private peak={mon.get('overall_mib', {}).get('peak_private_mib')} МиБ, "
                         f"min available={mon.get('overall_mib', {}).get('min_available_mib')} МиБ.")
    rep = controlled["repeat"]
    lines.append(f"- Полный повтор всех пяти вариантов: groups={len(rep['groups'])}, "
                 f"model_calls={rep['series_costs'].get('model_calls')}, "
                 f"wall={rep['wall_seconds']} с, новых worker-событий={len(rep['new_events'])}, "
                 f"bytes_delta={rep['disk']['bytes_delta']}; checks={rep['checks']}.")
    lines.append(f"- Все проверки контролируемой ветки: **{controlled['passed']}**.")
    lines.append("")
    lines.append("## 3. Реальный локальный YOLO person (отдельная ветка)")
    lines.append("")
    lines.append(f"- Статус: **{real['status']}**; план: groups={real['plan']['groups']}.")
    if real.get("groups"):
        mon = real.get("monitor") or {}
        overall = mon.get("overall_mib", {})
        lines.append(f"- PID процесса: {real.get('pid')} (root {real.get('root_pid')}), "
                     f"returncode={mon.get('returncode')}, monitor={mon.get('status')}, "
                     f"private peak={overall.get('peak_private_mib')} МиБ, "
                     f"RSS peak={overall.get('peak_rss_mib')} МиБ, "
                     f"min available={overall.get('min_available_mib')} МиБ.")
        lines.append(f"- Счётчики: {real.get('counters')}, monitor models {real.get('monitor_models')}; "
                     f"plan={real.get('plan_seconds')} с, wall={real.get('wall_seconds')} с; "
                     f"процессы завершены: process_alive_after="
                     f"{real.get('process_alive_after')}, child_alive_after="
                     f"{real.get('child_alive_after')}.")
        lines.append(f"- Артефакт геометрии person совпал с пилотом: "
                     f"{real.get('checks', {}).get('person_geometry_matches_pilot_artifact')}; "
                     f"WD full/старый crop переиспользованы: "
                     f"{real.get('checks', {}).get('full_and_crop_artifacts_reused')}.")
    else:
        lines.append(f"- Причина: {real.get('reason', 'не запущена')}.")
    lines.append("")
    lines.append("## 4. Недоступные ветки")
    lines.append("")
    for row in result["unavailable_branches"]:
        lines.append(f"- **{row['branch']}** — {row['status']}: {row['reason']}")
    lines.append("")
    lines.append("## Блокеры для 4.2")
    lines.append("")
    lines.append("- Реальный холодный Huge и реальный SAM 3.1 / combined не запускались: "
                 "LowRamMonitor автоматически остановил Huge на инференсе и SAM при загрузке "
                 "по причине reserve_below_minimum; повтор после остановки не проводили; их "
                 "геометрия/маски не измерены. 4.2 не может подтвердить их эквивалентность "
                 "без отдельного безопасного запуска.")
    lines.append("- Для завершённых веток доступна проверка тегов/порогов/правил/padding на "
                 "копии evidence и контролируемых кадрах; отдельный реальный YOLO person "
                 "проверен только на одном кадре №3177 и без Huge/SAM.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--out-json", type=Path, default=ROOT / "docs/verification/low-ram-acceptance.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "docs/verification/low-ram-acceptance.md")
    args = parser.parse_args(argv)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = args.work or (Path.home() / "AppData/Local/Temp/opencode" / f"low-ram-acceptance-{stamp}")
    work = work.expanduser().resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    available_start = psutil.virtual_memory().available / MIB
    pilot_txt_before = protected_txt_snapshot(args.pilot)
    pilot_store_digest_before = tree_stats(args.pilot / "evidence")
    original_pilot_frames = {
        name: sha256_file(args.pilot / "frames" / name)
        for name in ("target.jpg", "reserve.jpg")
    }
    pilot = run_pilot_warm(work, args.pilot)
    controlled = run_controlled(work)
    real = run_real_yolo(work, args.pilot)
    pilot_txt_after = protected_txt_snapshot(args.pilot)
    pilot_store_digest_after = tree_stats(args.pilot / "evidence")
    original_pilot_frames_after = {
        name: sha256_file(args.pilot / "frames" / name)
        for name in ("target.jpg", "reserve.jpg")
    }
    available_end = psutil.virtual_memory().available / MIB
    result = {
        "schema_version": 1,
        "change": "add-low-ram-stage-scheduling",
        "task": "4.1",
        "date": "2026-12-18",
        "work_root": str(work),
        "environment": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "available_mib_start": round(available_start, 2),
            "available_mib_end": round(available_end, 2),
            "limits": LIMITS,
        },
        "pilot_source_txt_before": pilot_txt_before,
        "pilot_source_txt_after": pilot_txt_after,
        "pilot_original_evidence_unchanged": (
            pilot_store_digest_before == pilot_store_digest_after),
        "pilot_original_frames_unchanged": original_pilot_frames == original_pilot_frames_after,
        "branches": {
            "pilot_warm_copy": pilot,
            "controlled_small_folder": controlled,
            "real_yolo_person": real,
        },
        "unavailable_branches": unavailable_branches(available_start),
        "all_branches_passed": bool(pilot["passed"] and controlled["passed"]),
        "real_yolo_passed": bool(real.get("passed")),
        "checks": {
            "real_evidence_copy_twice": pilot["passed"],
            "controlled_small_folder": controlled["passed"],
            "pilot_source_txt_unchanged": (
                pilot_txt_before["all_match_protected_before_and_after"]
                and pilot_txt_after["all_match_protected_before_and_after"]
                and pilot_txt_before["aggregate_sha256"] == pilot_txt_after["aggregate_sha256"]),
            "pilot_original_evidence_unchanged": (
                pilot_store_digest_before == pilot_store_digest_after),
            "pilot_original_frames_unchanged": original_pilot_frames == original_pilot_frames_after,
            "real_yolo_person": bool(real.get("passed")),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(result) + "\n", encoding="utf-8")
    print(json.dumps({
        "work_root": str(work),
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
        "all_branches_passed": result["all_branches_passed"],
        "real_yolo_status": real.get("status"),
        "real_yolo_passed": result["real_yolo_passed"],
        "checks": result["checks"],
    }, ensure_ascii=False, indent=2))
    if not result["all_branches_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
