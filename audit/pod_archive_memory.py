"""Linux stand: Manager-side memory while validating a prepared v2 archive.

Two strictly separate steps (task 3.2/4.1 of ``add-pod-compute-pipeline``):

* ``generate`` builds a synthetic fixture bundle (``archive.v2``,
  ``vocabulary.csv``, ``spec.json``, ``manifest.json``) in its own process.
  The producer's memory is never inside the measured peak.
  On low-RAM hosts use ``python -m audit.pod_archive_fixture --out FIXTURE
  --crops 1`` instead: a standalone synthetic-only producer with model
  imports blocked. It uses this same generator and stock filters.
* ``measure`` runs one ``validate-child`` process under ``LowRamMonitor``
  and reports sampled peak RSS / minimum available RAM from the monitor,
  sampled peak temporary-disk use of the validation scratch directory
  (``parity_store`` SQLite files), and exact facts recomputed from the
  data: archive size and SHA-256, vocabulary label counts, validated
  ranges, the region count taken from the rows ``validate`` actually
  checked, and the maximum memory estimate the production-style admission
  callback was asked to admit.

Sampled readings are maxima/minima over poll intervals, not exact
instants: a spike between polls can be missed, so sampled peak RSS is a
lower bound on the true peak and sampled minimum available RAM an upper
bound on the true worst moment. Exact readings are labelled exact.

No network, real Manager database, models, or personal data: scores and
geometry are synthetic and deterministic, so regenerating a bundle with
the same parameters reproduces the same archive bytes and hash.

    python -m audit.pod_archive_memory generate --out FIXTURE --crops 50
    python -m audit.pod_archive_memory measure --fixture FIXTURE --expect-crops 50
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Scripts.low_ram_monitor import LowRamLimits, LowRamMonitor, LowRamRefusal
from manager.pod_archive_check import dictionary, validate
from wdv3_server.archive_stream import V2
from wdv3_server.manifest import RESERVE

ARCHIVE_NAME = "archive.v2"
VOCABULARY_NAME = "vocabulary.csv"
SPEC_NAME = "spec.json"
MANIFEST_NAME = "manifest.json"
SCRATCH_NAME = "scratch"
BYTES_PER_MIB = 1024 * 1024
# Synthetic geometry: 1000x1000 image, boxes on a 10-column grid with a
# 90 px pitch starting at 10 px (60 px boxes). The last box bottom is
# 70 + 90 * row <= 1000, so rows 0..10 fit: at most 110 crops.
MAX_CROPS = 110
_SCORE_PERIOD = 10


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BYTES_PER_MIB), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Fixture generation (producer). Run separately; never monitored as Manager.
# ---------------------------------------------------------------------------

def _filter_fixture(ops, raw, options):
    """Reuse one score cycle only for this fixed single-detector fixture."""
    frame, = raw["frames"]
    regions = frame["detectors"]["person"]
    prefix = dict(frame, detectors={"person": regions[:_SCORE_PERIOD]})
    result = ops.apply_filters(
        ops.Bundle.pack("evidence", dict(raw, frames=[prefix])),
        options).data()["frames"][0]
    if len(regions) <= _SCORE_PERIOD:
        return result

    # Identical scores and rules give identical local decisions. The stock
    # merge replaces winners only on a strictly higher score, so later cycles
    # cannot change merged tags, first-source provenance or global reasons.
    # Share read-only local maps, but emit every geometry and global decision
    # in the original order for frame_signature and the real V2 Writer.
    filtered = result["detectors"]["person"]
    decisions = result["decisions"]
    by_region = [[] for _ in filtered]
    for item in decisions:
        if item["source"] == "person":
            by_region[item["region_id"]].append(item)
    for region in regions[_SCORE_PERIOD:]:
        i = region["region_id"]
        template = i % _SCORE_PERIOD
        filtered.append(dict(filtered[template], region_id=i,
                             bbox=region["bbox"], view=region["view"]))
        decisions.extend(dict(item, region_id=i) for item in by_region[template])
    return result


def generate_fixture(out_dir, crops, general=8000, character=1000, ratings=1):
    """Build one deterministic synthetic v2 bundle; return its manifest."""
    if type(crops) is not int or crops < 1:
        raise ValueError("crops must be a positive int")
    if crops > MAX_CROPS:
        raise ValueError(
            f"crops={crops} exceeds the synthetic 1000x1000 grid geometry "
            f"(max {MAX_CROPS} boxes: 10 columns x rows with bottom <= 1000)")
    for name, value in (("general", general), ("character", character), ("ratings", ratings)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative int")
    if general + character + ratings < 1:
        raise ValueError("at least one label is required")

    from Scripts.artifact_store import computation_key
    from Scripts.configs import DetectorConfig
    from Scripts.optimizer_parity import frame_signature
    from manager.optimizer_contract import digest as content_hash
    from manager.optimizer_contract import validate_profile
    from manager.optimizer_planner import policy_options
    from manager.pod_archive_check import _evidence_hash, view_for
    from wdv3_server.archive_stream import Writer
    from wdv3_server.contract import PROTOCOL, Plan, digest
    from wdv3_server.inference import Inference
    from wdv3_server.manifest import LIMITS, Original, schedule
    from wdv3_server.replay import _ops

    labels = {
        "general": [f"tag_g{i:05d}" for i in range(general)],
        "character": [f"tag_c{i:05d}" for i in range(character)],
        "ratings": [f"tag_r{i:05d}" for i in range(ratings)],
    }
    vocabulary = "name,category\n" + "".join(
        f"{name},0\n" for name in labels["general"]
    ) + "".join(f"{name},4\n" for name in labels["character"]) + "".join(
        f"{name},9\n" for name in labels["ratings"]
    )
    vocab_sha = hashlib.sha256(vocabulary.encode()).hexdigest()
    categories = {key: sorted(value) for key, value in labels.items()}
    wd_weights = _sha256("pod-archive-memory-wd-weights")
    det_weights = _sha256("pod-archive-memory-person-weights")
    det_identity = {
        "model_id": "person",
        "files": {"weights": det_weights},
        "weights_sha256": content_hash({"weights": det_weights}),
    }
    wd_identity = {
        "model_id": "vit",
        "files": {"weights": wd_weights, "selected_tags.csv": vocab_sha},
    }
    wd_identity["weights_sha256"] = content_hash({"weights": wd_weights})
    model = {
        "model_id": "vit",
        "identity": deepcopy(wd_identity),
        "categories": deepcopy(categories),
        "labels_count": general + character + ratings,
        "labels_sha256": _evidence_hash(categories),
    }
    raw_profile = {
        "schema_version": 1,
        "name": "synthetic-person",
        "tagger": {"model": "vit", "weights_sha256": wd_weights,
                   "labels_sha256": vocab_sha},
        "full": {"gen_threshold": 0.4, "char_threshold": 0.7},
        "detectors": [{
            "name": "person", "kind": "yolo", "model_path": "person.pt",
            "confidence": 0.3, "classes": [0], "enabled": True,
            "model_sha256": det_weights,
            "wd_view": {"padding_unit": "px", "padding_value": 2},
            "rules": {"region_gen_threshold": 0.15},
        }],
    }
    profile = validate_profile(deepcopy(raw_profile))
    detector = profile["detectors"][0]
    entry = Original("1" * 32, _sha256("pod-archive-memory-original"), 1234,
                     "png", 1000, 1000)
    plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                (entry.commitment,), schedule((entry,)),
                digest((raw_profile,)), LIMITS, "2" * 64, vocab_sha)
    spec = Inference(plan, (entry,), (raw_profile,))

    def score_dict(offset):
        return {
            "general": {name: (0.9 if (i + offset) % _SCORE_PERIOD == 0 else 0.01)
                        for i, name in enumerate(labels["general"])},
            "character": {name: (0.8 if (i + offset) % _SCORE_PERIOD == 0 else 0.01)
                          for i, name in enumerate(labels["character"])},
            "ratings": {name: 0.5 for name in labels["ratings"]},
        }

    size = [1000, 1000]
    rgb = _sha256("pod-archive-memory-rgb")
    pixels = computation_key(
        "pixels", dict(size=size, mode="RGB", pixels=rgb,
                       decode="exif-rgb-white-alpha-v1"))
    boxes = []
    for i in range(crops):
        column, row = i % 10, i // 10
        boxes.append([10 + column * 90, 10 + row * 90,
                      70 + column * 90, 70 + row * 90])
    full = score_dict(0)
    score_cycle = [score_dict(i + 1) for i in range(min(crops, _SCORE_PERIOD))]
    regions = []
    for i, box in enumerate(boxes):
        regions.append(dict(
            region_id=i, class_id=0, confidence=0.92, bbox=box,
            view=view_for(box, size, detector["wd_view"], rgb),
            **score_cycle[i % _SCORE_PERIOD]))
    settings = [DetectorConfig(
        "person", "models/person.pt", confidence=detector["confidence"],
        classes=list(detector["classes"]),
        wd_view=dict(schema_version=1, **detector["wd_view"]),
        **deepcopy(detector["rules"])).to_dict()]
    geometry = [{
        "name": "person", "model_path": "models/person.pt",
        "confidence": detector["confidence"], "classes": list(detector["classes"]),
        "device": "auto", "download_missing": True,
        "model_identity": deepcopy(det_identity),
    }]
    frame = {
        "image_id": _evidence_hash([rgb, size]), "pixel_identity": pixels,
        "image_size": size, "full_image": deepcopy(full),
        "detectors": {"person": regions}, "source_settings": settings,
        "geometry": {"yolo": geometry, "sam": [], "sam_model": None},
        "image_index": 0,
    }
    raw = {"model": deepcopy(model), "frames": [frame]}
    ops = _ops()
    result = _filter_fixture(ops, raw, policy_options(profile))

    seen = set()

    def stage(kind, inputs, payload, stage_model, source=None, parents=None):
        key = computation_key(kind, dict(inputs=inputs, dependencies=[],
                                         model=stage_model))
        publication = {"run_id": _sha256("run-" + key)[:32], "generation": 1,
                       "publication_id": _sha256("pub-" + key)[:32]}
        artifact = content_hash(dict(schema_version=1, computation_key=key,
                                     stage=kind, **publication, dependencies=[],
                                     blobs={}, payload=payload))
        row = {"stage": kind, "computation_key": key,
               "status": "reused" if key in seen else "computed",
               "artifact_id": artifact, "source": source,
               "inputs": inputs, "publication": publication}
        seen.add(key)
        if parents is not None:
            row["parents"] = parents
        return row

    stages = [stage("wd_full", {"pixels": pixels}, deepcopy(full), wd_identity)]
    geometry_stage = stage(
        "yolo_geometry",
        {"pixels": pixels,
         "geometry": {"confidence": detector["confidence"],
                      "classes": list(detector["classes"]), "kind": "yolo"}},
        {"regions": [{"region_id": i, "class_id": 0, "confidence": 0.92,
                      "bbox": box} for i, box in enumerate(boxes)]},
        det_identity, source="person")
    stages.append(geometry_stage)
    for i, region in enumerate(regions):
        payload = {key: deepcopy(region[key])
                   for key in ("general", "character", "ratings")}
        stages.append(stage(
            "wd_crop",
            {"pixels": _sha256(json.dumps([rgb, "person", i])),
             "crop_policy": region["view"]["fingerprint"]},
            payload, wd_identity,
            parents=[{"geometry": geometry_stage["computation_key"],
                      "region": i}]))
    facts = {"ref": entry.ref, "image_sha256": entry.image_sha256,
             "size": entry.size, "width": size[0], "height": size[1],
             "pixel_sha256": _sha256("pod-archive-memory-encoded"),
             "format": "PNG", "status": "verified"}
    caption = ops.formatted_text(result)
    row = {"index": 0, "profile": 0, "identity": facts, "raw": raw,
           "result": result, "stages": stages,
           "parity": frame_signature(result), "rgb_sha256": rgb,
           "caption": caption}

    def local_counts(record):
        return sum(1 for category in ("general", "character")
                   for item in record["decisions"][category].values()
                   if item["status"] == "rejected")

    local_rejected = local_counts(result["full_image"]) + sum(
        local_counts(record) for record in result["detectors"]["person"])
    global_rejected = sum(1 for item in result["decisions"]
                          if item["status"] == "rejected")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / ARCHIVE_NAME
    with archive_path.open("w", encoding="utf-8", newline="") as stream:
        writer = Writer(stream)
        writer.section("header", dict(schema=V2, **asdict(spec)))
        writer.row(row)
        writer.section("end", {"end": plan.sha256, "counters": [{
            "wd_load": 1, "wd_inference": 1 + crops,
            "yolo_load": 1, "yolo_inference": 1, "sam_inference": 0}]})
    (out_dir / VOCABULARY_NAME).write_bytes(vocabulary.encode())
    (out_dir / SPEC_NAME).write_text(
        json.dumps(asdict(spec), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    manifest = {
        "schema": "pod-archive-memory-fixture-v1",
        "crops_requested": crops,
        "regions_generated": len(regions),
        "labels": {**{key: len(value) for key, value in labels.items()},
                   "total": general + character + ratings},
        "decisions_rejected_exact": {"local": local_rejected,
                                     "global": global_rejected},
        "vocabulary_sha256": vocab_sha,
        "archive": {"file": ARCHIVE_NAME, "bytes": archive_path.stat().st_size,
                    "sha256": _file_sha256(archive_path)},
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Validator child (the measured Manager process). Internal command.
# ---------------------------------------------------------------------------

def _load_spec(bundle):
    from wdv3_server.contract import Plan
    from wdv3_server.inference import Inference
    from wdv3_server.manifest import Original

    raw = json.loads((bundle / SPEC_NAME).read_text(encoding="utf-8"))
    plan = Plan(**dict(raw["plan"], inputs=tuple(raw["plan"]["inputs"]),
                       ends=tuple(raw["plan"]["ends"])))
    entries = tuple(Original(**entry) for entry in raw["entries"])
    profiles = tuple(dict(profile) for profile in raw["profiles"])
    return Inference(plan, entries, profiles)


def _validate_child(bundle, scratch=None):
    import manager.pod_archive_check as check

    bundle = Path(bundle).resolve()
    spec = _load_spec(bundle)
    labels = dictionary(bundle / VOCABULARY_NAME, spec.plan.vocabulary_sha256)
    if scratch is None:
        scratch = _make_own_scratch(bundle)
    else:
        scratch = Path(scratch).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
    estimate = {"max_bytes": 0, "calls": 0}
    monitor = LowRamMonitor()

    def admit(size):
        # Production admission shape (manager.pod_archive.memory): the
        # requested estimate must fit above the 768 MiB reserve.
        estimate["max_bytes"] = max(estimate["max_bytes"], size)
        estimate["calls"] += 1
        if monitor.preflight()["available_bytes"] < RESERVE + size:
            raise MemoryError(f"admission refused for estimate {size}")

    # Count regions from the exact row objects validate() checks. The
    # wrapper only sums skeleton lengths; checking itself is untouched.
    counted = {"regions": 0, "rows": 0}
    original_check = check.check_record

    def counting_check(row, *args, **kwargs):
        counted["regions"] += sum(
            len(rows) for rows in row["result"]["detectors"].values())
        counted["rows"] += 1
        return original_check(row, *args, **kwargs)

    started = time.perf_counter()
    check.check_record = counting_check
    try:
        with (bundle / ARCHIVE_NAME).open("rb") as stream:
            ranges = list(validate(stream, spec, labels, admit,
                                   schema=V2, scratch=scratch))
    finally:
        check.check_record = original_check
    print(json.dumps({
        "regions_exact": counted["regions"],
        "rows_checked": counted["rows"],
        "labels_total_exact": sum(len(names) for names in labels.values()),
        "ranges": ranges,
        "memory_estimate_max_bytes": estimate["max_bytes"],
        "memory_estimate_calls": estimate["calls"],
        "elapsed_seconds": time.perf_counter() - started,
    }, sort_keys=True), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Measurement harness (parent). The producer is never inside this tree.
# ---------------------------------------------------------------------------

def _tree_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _make_own_scratch(bundle):
    """Create this run's own scratch subdir inside the bundle.

    A pre-existing ``scratch`` directory in the bundle is foreign state:
    it is never cleared, listed for deletion, or reused. Each measurement
    gets a fresh unique ``.validate-scratch-*`` directory that only this
    run owns (and removes again), so neighbouring measurements and any
    foreign sentinel files beside it stay untouched.
    """
    bundle = Path(bundle).resolve()
    bundle.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".validate-scratch-", dir=bundle))


def measure_fixture(bundle, *, expect_crops=None, poll_seconds=0.1, timeout=1800):
    """Validate a prepared bundle in a monitored child; return the report."""
    if type(poll_seconds) not in (int, float) or not 0 < poll_seconds <= 60:
        raise ValueError("poll_seconds must be in (0, 60]")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ValueError("timeout must be positive")
    # Absolute before anything (cwd changes, child argv, log/scratch paths).
    bundle = Path(bundle).resolve()
    required = [bundle / ARCHIVE_NAME, bundle / VOCABULARY_NAME,
                bundle / SPEC_NAME]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"fixture bundle incomplete, missing: {missing}")
    archive_path = bundle / ARCHIVE_NAME
    archive = {"file": ARCHIVE_NAME, "bytes": archive_path.stat().st_size,
               "sha256": _file_sha256(archive_path)}
    manifest_path = bundle / MANIFEST_NAME
    generation = None
    if manifest_path.is_file():
        generation = json.loads(manifest_path.read_text(encoding="utf-8"))
        archive["sha256_matches_manifest"] = (
            generation.get("archive", {}).get("sha256") == archive["sha256"])
        if not archive["sha256_matches_manifest"]:
            raise ValueError("archive SHA-256 does not match generation manifest")
    labels = dictionary(bundle / VOCABULARY_NAME,
                         _load_spec(bundle).plan.vocabulary_sha256)

    scratch = _make_own_scratch(bundle)

    disk_peak = {"bytes": 0, "samples": 0}
    stop_sampling = threading.Event()

    def sample_disk():
        while not stop_sampling.wait(poll_seconds):
            disk_peak["bytes"] = max(disk_peak["bytes"], _tree_size(scratch))
            disk_peak["samples"] += 1

    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) if not existing else str(REPO_ROOT) + os.pathsep + existing)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    argv = [sys.executable, "-B", "-m", "audit.pod_archive_memory",
            "validate-child", str(bundle), str(scratch)]
    monitor = LowRamMonitor(LowRamLimits(poll_seconds=poll_seconds))
    # One unique log per run: a shared measure.log would be truncated by
    # any neighbouring measurement of the same bundle.
    log_fd, log_name = tempfile.mkstemp(prefix=".measure-", suffix=".log",
                                        dir=bundle)
    log_path = Path(log_name)
    returncode = None
    refused = None
    try:
        with os.fdopen(log_fd, "w+b") as log:
            try:
                handle = monitor.start(argv, cwd=str(REPO_ROOT), env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            except LowRamRefusal as error:
                # Refused before launch (reserve/telemetry): report it as a
                # refusal, never as a successful or empty measurement.
                refused = error
            else:
                sampler = threading.Thread(target=sample_disk, name="disk-sampler",
                                           daemon=True)
                sampler_started = False
                try:
                    sampler.start()
                    sampler_started = True
                    returncode = handle.wait(timeout=timeout)
                except Exception:
                    # Sampler startup (or the wait itself) failed: stop the
                    # monitored child and reap it with a bounded wait
                    # before any scratch/log cleanup happens.
                    try:
                        handle.stop("sampler_failed",
                                    "disk sampler could not start; child stopped")
                    except Exception:
                        pass
                    try:
                        returncode = handle.wait(timeout=30)
                    except Exception:
                        returncode = None
                finally:
                    stop_sampling.set()
                    if sampler_started:
                        sampler.join(timeout=5)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    monitor_report = monitor.report()
    overall = monitor_report["overall"]
    log_text = log_path.read_bytes().decode("utf-8", "replace")
    try:
        log_path.unlink()
    except OSError:
        pass
    child = None
    for line in reversed(log_text.splitlines()):
        if line.startswith("{"):
            try:
                child = json.loads(line)
            except ValueError:
                child = None
            break
    report = {
        "fixture": {
            "archive_exact": archive,
            "labels_exact": {**{key: len(names) for key, names in labels.items()},
                             "total": sum(len(n) for n in labels.values())},
            "generation_manifest": generation,
        },
        "validated_exact": child,
        "expect_crops": expect_crops,
        "regions_match_expect": (
            None if expect_crops is None or child is None
            else child["regions_exact"] == expect_crops),
        "sampled": {
            "peak_rss_bytes": overall["peak_rss_bytes"],
            "peak_private_bytes": overall["peak_private_bytes"],
            "min_available_bytes": overall["min_available_bytes"],
            "monitor_samples": overall["samples"],
            "elapsed_seconds": overall["elapsed_seconds"],
            "poll_seconds": poll_seconds,
            "peak_tmp_disk_bytes": disk_peak["bytes"],
            "disk_samples": disk_peak["samples"],
            "kind": "sampled maxima/minima over poll intervals, not exact instants",
        },
        "monitor": {
            "status": "refused" if refused is not None else monitor_report["status"],
            "stop_reason": refused.reason if refused is not None
            else monitor_report["stop_reason"],
            "diagnosis": str(refused) if refused is not None
            else monitor_report["diagnosis"],
            "returncode": returncode,
            "tree_limit_bytes": monitor_report["limits"]["tree_limit_bytes"],
            "reserve_bytes": monitor_report["limits"]["reserve_bytes"],
        },
        "child_log_tail": log_text[-2000:],
    }
    return report


def measure_exit_code(report):
    """CLI exit code: success only on rc 0 and an expectation match (if given)."""
    if report["monitor"]["returncode"] != 0:
        return 1
    if report.get("regions_match_expect") is False:
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="build a synthetic fixture bundle")
    gen.add_argument("--out", required=True)
    gen.add_argument("--crops", type=int, required=True)
    gen.add_argument("--general", type=int, default=8000)
    gen.add_argument("--character", type=int, default=1000)
    gen.add_argument("--ratings", type=int, default=1)
    mea = sub.add_parser("measure", help="validate a prepared bundle under LowRamMonitor")
    mea.add_argument("--fixture", required=True)
    mea.add_argument("--expect-crops", type=int, default=None)
    mea.add_argument("--poll-seconds", type=float, default=0.1)
    mea.add_argument("--timeout", type=float, default=1800)
    mea.add_argument("--out", default=None, help="also write the JSON report here")
    child = sub.add_parser("validate-child", help="internal measured validator")
    child.add_argument("fixture")
    child.add_argument("scratch", nargs="?", default=None)
    args = parser.parse_args(argv)
    if args.command == "generate":
        print(json.dumps(generate_fixture(args.out, args.crops, args.general,
                                          args.character, args.ratings),
                         indent=1, sort_keys=True))
        return 0
    if args.command == "measure":
        report = measure_fixture(args.fixture, expect_crops=args.expect_crops,
                                 poll_seconds=args.poll_seconds,
                                 timeout=args.timeout)
        text = json.dumps(report, indent=1, sort_keys=True)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        return measure_exit_code(report)
    return _validate_child(args.fixture, args.scratch)


if __name__ == "__main__":
    raise SystemExit(main())
