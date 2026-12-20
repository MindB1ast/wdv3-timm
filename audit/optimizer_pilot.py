"""Reproduce the local, research-only Huge optimizer pilot (no downloads)."""

import argparse
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import sys
import time

import psutil

from Scripts.inference_plan import file_digest
from manager import optimizer_data as data, optimizer_store as store
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_contract import canonical, METRIC_POLICY_VERSION
from manager.optimizer_method import install as install_method
from manager.optimizer_memory import OptimizerMemory
from manager.optimizer_queue import LocalWorker
from manager.catalog import Catalog

ROOT = Path(__file__).resolve().parents[1]
WD = "animetimm/convnextv2_huge.dbv4-full"
CONDITIONS = {"tag_definitions": "none-pilot", "dataset_context": "shinobu-dress-pilot",
              "normalization": "canonical-tag-v1"}
VARIANTS = {
    "full": [{"op": "set_full_threshold", "category": "general", "value": 0.35}],
    "threshold": [{"op": "set_full_threshold", "category": "general", "value": 0.25}],
    "yolo": [{"op": "set_enabled", "detector": name, "enabled": True} for name in ("person", "face")],
    "rule": [
        {"op": "set_rule_tags", "detector": "person", "field": "only_from_source", "value": ["bow", "ribbon"]},
    ],
    "padding": [
        {"op": "set_padding", "detector": "face", "view": "wd_view", "unit": "percent", "value": 20},
    ],
    "sam": [{"op": "set_enabled", "detector": "accessory_sam", "enabled": True}],
}
VARIANTS["rule"] = VARIANTS["yolo"] + VARIANTS["rule"]
VARIANTS["padding"] = VARIANTS["yolo"] + VARIANTS["padding"]
VARIANTS["combined"] = VARIANTS["yolo"] + VARIANTS["sam"]


def save(path, value):
    path.write_text(canonical(value) + "\n", encoding="utf-8")


def checksum(path):
    return file_digest(path) if path.is_file() else None


def protected(args):
    paths = sorted(args.image.parent.glob("*.txt"))
    paths.extend(sorted(args.blind.glob("*.txt")))
    # Read only digest metadata for reference.json; do not open it. Its
    # unchanged bytes can be checked using the prior journal's fixed digest
    # only if access is explicitly allowed; here use file stat instead.
    ref = args.blind.parent / "reference.json"
    stat = ref.stat() if ref.is_file() else None
    return {"txt": {str(path): checksum(path) for path in paths},
            "reference_stat": None if stat is None else [stat.st_size, stat.st_mtime_ns]}


def prepare(args):
    work = args.work
    work.mkdir(parents=True, exist_ok=False)
    sample_folder = work / "frames"
    sample_folder.mkdir()
    save(work / "protected-before.json", protected(args))
    wd_path = ROOT / "models/taggers" / WD
    local_sam = ROOT / "models/sam3"
    yolo_paths = {name: args.yolo / filename for name, filename in (
        ("person", "person_yolov8s-seg.pt"), ("face", "face_yolov9c.pt"),
    )}
    raw_images = [path.read_bytes() for path in (args.image, args.other)]
    catalog = Catalog(work / "manager")
    optimizer_data = data.OptimizerData(catalog)
    optimizer_data.register_pilot_pixels([path.read_bytes() for path in sorted(args.blind.glob("*.png"))])
    frames = []
    for name, raw in zip(("target.jpg", "reserve.jpg"), raw_images, strict=True):
        (sample_folder / name).write_bytes(raw)
        frames.append({"id": name, **data.image_identity(raw), "label_status": "none"})
    vocabulary = wd_path / "selected_tags.csv"
    snapshot = {"schema_version": 1, "frames": frames, "vocabulary_sha256": checksum(vocabulary)}
    with catalog.open(True) as db:
        for seed in range(32):
            _, assignments = data.plan_split(db, snapshot, load_image=lambda name: (sample_folder / name).read_bytes(),
                                             seed=str(seed))
            if any(part == "search" and members[0]["id"] == "target.jpg" for _, part, members in assignments):
                break
        else:
            raise RuntimeError("Could not isolate target for search")
        split = data.seal_split(db, snapshot, load_image=lambda name: (sample_folder / name).read_bytes(),
                                seed=str(seed), author="research-only pilot")
    actual = catalog.register(sample_folder, True)
    catalog.scan(actual)
    base = {
        "schema_version": 1, "name": "Huge bow/ribbon pilot (research only)",
        "tagger": {"model": WD, "labels_sha256": checksum(vocabulary),
                   "weights_sha256": checksum(wd_path / "model.safetensors")},
        "full": {"gen_threshold": 0.35, "char_threshold": 0.75},
        "detectors": [
            {"name": name, "kind": "yolo", "model_path": name, "model_sha256": checksum(path),
             "confidence": 0.25, "classes": [0], "enabled": False}
            for name, path in yolo_paths.items()
        ] + [{"name": "accessory_sam", "kind": "sam", "enabled": False,
              "prompt": "ribbon bow", "confidence": 0.45, "mask_threshold": 0.5,
              "min_mask_area_px": 32, "max_regions": 2}],
    }
    worker = {"python": str(args.python.resolve(strict=True)), "workspace": str(ROOT), "dataset_root": str(sample_folder),
              "store_path": str(work / "evidence"), "wd_models": {WD: str(wd_path)},
              "yolo_models": {name: str(path) for name, path in yolo_paths.items()},
              "sam_models": {"accessory_sam": str(local_sam)}, "device": "cpu",
              "mode": "reuse", "attempt_seconds": 250}
    profile = store.OptimizerStore(catalog).save_profile(base)
    key, operator = token_urlsafe(32), token_urlsafe(32)
    method = install_method(catalog, (ROOT / "docs/optimizer-method.md").read_text(encoding="utf-8"))
    grant = {
        "token_sha256": digest_secret(key), "split_id": split, "profile_id": profile["id"],
        "method_id": method,
        "versions": worker_versions(worker), "worker": worker, "conditions": CONDITIONS,
        "hypothesis": {"schema_version": 1, "problem": "Различия bow и ribbon",
                       "change": "Порог, правило, padding и сравнение источников",
                       "targets": {"detectors": ["person", "face", "accessory_sam"], "tags": ["bow", "ribbon"]},
                       "expected_effect": "Измерить изменения и стоимость без подтверждения качества"},
        "bounds": {"schema_version": 1, "operations": ["set_full_threshold", "set_enabled", "set_rule_tags", "set_padding"],
                   "detectors": ["person", "face", "accessory_sam"], "classes": [0],
                   "fields": ["only_from_source"],
                   "ranges": {name: {"min": low, "max": high} for name, low, high in (
                       ("threshold", 0.25, 0.35), ("confidence", 0.25, 0.45), ("mask_threshold", 0.5, 0.5),
                       ("padding_px", 0, 0), ("padding_fraction", 0, 0), ("padding_percent", 0, 20),
                       ("min_mask_area_px", 32, 32), ("max_regions", 2, 2))}},
        "metric": {"schema_version": 1, "metric": "F1-score", "direction": "maximize",
                   "epsilon": 1e-8, "policy_version": METRIC_POLICY_VERSION, "min_coverage": 1,
                   "min_samples": 2, "min_improvement": 0.01, "allowed_regressions": {"F1-score": 0}},
        "budget": {"schema_version": 1, "max_candidates": len(VARIANTS), "max_attempts": len(VARIANTS),
                   "max_seconds": 1800, "max_cost": 0},
    }
    save(catalog.data / "optimizer-access.json", {
        "schema_version": 1, "operator_token_sha256": digest_secret(operator), "grants": {"pilot": grant},
    })
    (work / "agent-token.txt").write_text(key, encoding="ascii")
    save(work / "inputs.json", {"sources": [str(args.image), str(args.other)], "frames": frames,
                              "seed": seed, "variants": VARIANTS, "vocabulary_file": str(vocabulary)})
    access = OptimizerAccess(catalog)
    run = access.create_run("pilot")
    save(work / "run.json", {"run": run, "split": split})
    return access, run


def digest_secret(value):
    from hashlib import sha256

    return sha256(value.encode("ascii")).hexdigest()


def worker_versions(worker):
    command = [worker["python"], "-c",
               "import sys,json; from Scripts.optimizer_versions import observed_versions;"
               "print(json.dumps(observed_versions(json.load(sys.stdin))))"]
    result = subprocess.run(command, input=canonical(worker), text=True, capture_output=True,
                            check=True, timeout=120, cwd=ROOT)
    return json.loads(result.stdout)


def monitored_launch(self, directory):
    """Same queue worker, with additional physical-memory and commit monitoring."""
    request = json.loads((directory / "request.json").read_bytes())
    with (directory / "worker.log").open("wb") as stream:
        command = [self.python, "-u", "-m", "audit.optimizer_pilot_worker", str(directory)]
        worker = subprocess.Popen(
            command,
            cwd=self.workspace, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        )
        proc = psutil.Process(worker.pid)
        peak, rss_peak, free_floor = 0, 0, psutil.virtual_memory().available
        pressure = 0
        stop = None
        while worker.poll() is None:
            private, rss = 0, 0
            try:
                children = proc.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            for child in [proc, *children]:
                try:
                    info = child.memory_info()
                    private += info.private
                    rss += info.rss
                except psutil.NoSuchProcess:
                    continue
            peak, rss_peak = max(peak, private), max(rss_peak, rss)
            vm = psutil.virtual_memory()
            free_floor = min(vm.available, free_floor)
            pressure = pressure + 1 if vm.available < 96 * 1024**2 else 0
            if private > 5 * 1024**3 or pressure >= 16 or time.monotonic() > request["deadline"] + 5:
                stop = "private_limit" if private > 5 * 1024**3 else "physical_pressure" if pressure >= 16 else "deadline"
                for child in [*children, proc]:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                break
            time.sleep(0.5)
        code = worker.wait(timeout=15)
        if stop:
            psutil.wait_procs(children, timeout=15)
    save(directory / "monitor.json", {"private_peak": peak, "rss_peak": rss_peak,
                                     "available_floor": free_floor, "stop": stop, "exit_code": code})
    return code


def collect(work, access, run):
    catalog = access.catalog
    metadata = json.loads((work / "run.json").read_bytes())
    ctx = data.AccessContext("memory", metadata["split"], run)
    memory = OptimizerMemory(catalog)
    queue = access.queues["pilot"]
    progress = queue.status(run)
    indexed = {name: item for name, item in zip(VARIANTS, progress["items"])}
    summary = {}
    with catalog.open() as db:
        frames = data._eligible_frames(db, ctx.split_id, "search")
        selected = [(frame, ref) for frame, ref in frames if frame["id"] == "target.jpg"]
        row = db.execute("SELECT id,head FROM images WHERE path='target.jpg' AND present").fetchone()
    bindings = {ref: (row["id"], row["head"]) for _, ref in selected}
    vocabulary = (ROOT / "models/taggers" / WD / "selected_tags.csv").read_bytes()
    for name, item in indexed.items():
        attempt = item["attempt"]
        if not attempt:
            continue
        folder = queue.root / attempt
        record = {"position": item["position"], "attempt": attempt, "state": item["state"]}
        for filename in ("receipt.json", "monitor.json"):
            path = folder / filename
            record[filename] = json.loads(path.read_bytes()) if path.exists() else None
        summary[name] = record
    save(work / "measurements.json", summary)
    outcomes = {}
    for name, base in (("threshold", "full"), ("yolo", "full"), ("rule", "yolo"),
                       ("padding", "yolo"), ("sam", "full"), ("combined", "yolo")):
        if indexed[base]["state"] not in ("completed", "reused") or not indexed[name]["attempt"]:
            continue
        try:
            outcomes[name] = memory.record_trial(ctx, indexed[base]["attempt"], indexed[name]["attempt"],
                                                 frame_versions=bindings, vocabulary_bytes=vocabulary,
                                                 conditions=CONDITIONS)
        except (ValueError, KeyError) as exc:
            outcomes[name] = {"issue": str(exc)}
    save(work / "memory.json", {"recorded": outcomes, "search": memory.search(ctx, conditions=CONDITIONS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--blind", type=Path, required=True)
    parser.add_argument("--yolo", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    parser.add_argument("--collect-only", action="store_true",
                        help="Reconcile and collect an interrupted series without launching inference")
    args = parser.parse_args()
    args.work = args.work.resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                      YOLO_CONFIG_DIR=str(args.work / "yolo-settings"),
                      WDV3_PILOT_TEMP=str(args.work / "sam-temp"))
    if args.collect_only:
        access = OptimizerAccess(Catalog(args.work / "manager"))
        run = json.loads((args.work / "run.json").read_bytes())["run"]
    else:
        access, run = prepare(args)
    queue = access.queues["pilot"]
    LocalWorker.launch = monitored_launch
    try:
        if args.collect_only:
            summary = queue.reconcile(run)
        else:
            queue.enqueue(run, list(VARIANTS.values()))
            summary = queue.advance(run)
        save(args.work / "queue.json", summary)
        if summary["reason"] == "needs_reconciliation":
            save(args.work / "reconcile.json", queue.reconcile(run))
        collect(args.work, access, run)
    finally:
        before = json.loads((args.work / "protected-before.json").read_bytes())
        after = protected(args)
        save(args.work / "protected-after.json", after)
        if before != after:
            raise RuntimeError("Protected sources changed")


if __name__ == "__main__":
    main()
