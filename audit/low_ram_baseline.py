"""Reproducible counter baseline for the existing frame-by-frame optimizer path.

Uses only local fixtures, no real weights or working datasets. The historical
real-model pilot (#3177) is documented separately in docs/verification/low-ram-baseline.md
and is never reproduced here.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from io import BytesIO
from pathlib import Path
import tempfile

from PIL import Image

from Scripts.artifact_store import ArtifactStore
from Scripts.inference_plan import file_digest
from Scripts.optimizer_executor import CandidateExecutor


def _fixture(dataset, root):
    frames = []
    for index, color in enumerate((("red", "green", "blue"), ("blue", "red", "green"),
                                   ("green", "blue", "red")), 1):
        path = dataset / f"frame-{index:02d}.png"
        with Image.new("RGB", (12, 10), color[0]) as image:
            image.paste(color[1], (1 + index, 1, 4 + index, 4))
            image.paste(color[2], (6, 3 + index, 10, 6 + index))
            image.save(path)
        frames.append({"id": path.name, "image_sha256": file_digest(path)})

    wd = root / "wd"
    wd.mkdir()
    (wd / "model.safetensors").write_bytes(b"fixture WD weights")
    (wd / "selected_tags.csv").write_text(
        "name,category\nbow,0\nribbon,0\nhair,0\nsafe,9\n", encoding="utf-8")
    (wd / "config.json").write_text(json.dumps({
        "num_classes": 4,
        "pretrained_cfg": {"input_size": [3, 32, 32], "mean": [0.5] * 3,
                           "std": [0.5] * 3, "interpolation": "bilinear"},
    }), encoding="utf-8")
    yolo = root / "body.pt"
    yolo.write_bytes(b"fixture YOLO weights")
    sam = root / "sam"
    sam.mkdir()
    for name in ("model.safetensors", "config.json", "processor_config.json",
                 "tokenizer_config.json", "tokenizer.json"):
        (sam / name).write_bytes(b"fixture SAM metadata")
    return frames, wd, yolo, sam


def _mask_blob(store):
    with Image.new("L", (12, 10), 0) as mask:
        mask.paste(255, (2, 2, 6, 6))
        buffer = BytesIO()
        mask.save(buffer, format="PNG")
    return store.put_blob(buffer.getvalue())


def _profile(wd_name, yolo_name):
    return {
        "schema_version": 1, "name": "baseline", "tagger": {"model": "vit"},
        "full": {"gen_threshold": 0.6, "char_threshold": 0.7},
        "detectors": [
            {"name": "body", "kind": "yolo", "model_path": yolo_name,
             "confidence": 0.3, "classes": [0], "enabled": False},
            {"name": "face", "kind": "yolo", "model_path": yolo_name,
             "confidence": 0.5, "classes": [0], "enabled": False},
            {"name": "ornament", "kind": "sam", "prompt": "hair bow",
             "confidence": 0.4, "mask_threshold": 0.5, "min_mask_area_px": 1,
             "max_regions": 4, "enabled": False,
             "view": {"mode": "mask", "padding_unit": "fraction", "padding_value": 0.25}},
        ],
    }


def _variants(profile):
    base = deepcopy(profile)
    regional = deepcopy(base)
    regional["detectors"][0]["enabled"] = True

    threshold = deepcopy(base)
    threshold["full"]["gen_threshold"] = 0.4

    rule = deepcopy(regional)
    rule["detectors"][0]["rules"] = {"only_from_source": ["bow"]}

    padding = deepcopy(regional)
    padding["detectors"][0]["wd_view"] = {
        "edge_policy": "redistribute", "padding_unit": "px",
        "padding_value": 2, "background_rgb": [255, 255, 255]}

    confidence = deepcopy(regional)
    confidence["detectors"][0]["confidence"] = 0.8

    face = deepcopy(regional)
    face["detectors"][1]["enabled"] = True

    sam = deepcopy(base)
    sam["detectors"][2]["enabled"] = True

    return [
        ("base", base), ("regional", regional), ("threshold", threshold),
        ("rule", rule), ("padding", padding), ("confidence", confidence),
        ("face", face), ("sam", sam), ("base-repeat", deepcopy(base)),
    ]


class _Metrics:
    def __init__(self, store):
        self.store = store
        self.mask_blob = _mask_blob(store)
        self.reset()

    def reset(self):
        self.loaded = {"wd": False, "yolo": False, "sam": False}
        self.loads = {"wd": 0, "yolo": 0, "sam": 0}
        self.inputs = {"wd": 0, "yolo": 0, "sam": 0}
        self.calls = {"wd": 0, "yolo": 0, "sam": 0}

    def _touch(self, kind):
        self.calls[kind] += 1
        if not self.loaded[kind]:
            self.loaded[kind] = True
            self.loads[kind] += 1

    def wd(self, images):
        self._touch("wd")
        self.inputs["wd"] += len(images)
        rows = []
        for image in images:
            digest = file_digest_from_bytes(image.tobytes()) + image.width
            rows.append({
                "general": {"bow": round(0.20 + (digest % 50) / 100, 4),
                            "ribbon": round(0.10 + (digest % 30) / 100, 4),
                            "hair": round(0.30 + (digest % 40) / 100, 4)},
                "character": {}, "ratings": {"safe": 0.9}})
        return rows

    def yolo(self, image, source):
        self._touch("yolo")
        self.inputs["yolo"] += 1
        width, height = image.size
        if source["name"] == "face":
            box = [2, 2, width - 2, height - 2]
        else:
            box = [1, 1, width - 1, height - 1]
        return {"regions": [{"bbox": box, "class_id": 0, "confidence": 0.9}]}

    def sam(self, image, source):
        self._touch("sam")
        self.inputs["sam"] += 1
        return {"regions": [{"bbox": [2, 2, 6, 6], "mask_blob": self.mask_blob,
                             "segmentation_score": 0.9}]}


def file_digest_from_bytes(data):
    import hashlib
    return int(hashlib.sha256(data).hexdigest()[:8], 16)


def run_baseline():
    with tempfile.TemporaryDirectory(dir="temp", prefix="low-ram-baseline-") as name:
        work = Path(name)
        dataset = work / "frames"
        dataset.mkdir()
        frames, wd, yolo, sam = _fixture(dataset, work)
        store = ArtifactStore(dataset, work / "artifacts")
        profile = _profile(wd.name, yolo.name)
        metrics = _Metrics(store)
        hooks = {"wd": metrics.wd, "yolo": metrics.yolo, "sam": metrics.sam}

        class CountingExecutor(CandidateExecutor):
            decoded = 0

            @contextmanager
            def _image(self, frame_name, checksum):
                CountingExecutor.decoded += 1
                with super()._image(frame_name, checksum) as image:
                    yield image

        executor = CountingExecutor(
            store, wd_models={"vit": wd}, yolo_models={yolo.name: yolo},
            sam_models={"ornament": sam}, hooks=hooks)
        rows = []
        totals = {"loads": {"wd": 0, "yolo": 0, "sam": 0},
                  "inputs": {"wd": 0, "yolo": 0, "sam": 0},
                  "calls": {"wd": 0, "yolo": 0, "sam": 0},
                  "geometry_attempts": {}}
        for variant_name, variant in _variants(profile):
            metrics.reset()
            report = executor.run(variant, frames)
            if not report["complete"]:
                raise RuntimeError(f"{variant_name}: {report['issues']}")
            calls = report["costs"]["model_calls"]
            geometry = report["costs"]["geometry_attempts"]
            rows.append({
                "variant": variant_name,
                "complete": report["complete"],
                "frames": len(report["frames"]),
                "model_loads_proxy": dict(metrics.loads),
                "hook_inputs": dict(metrics.inputs),
                "hook_calls": dict(metrics.calls),
                "runtime_model_calls": {
                    key: calls.get(key, 0) for key in
                    ("wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference")},
                "geometry_attempts": geometry,
                "evidence_refs": sorted({row["evidence_ref"] for row in report["frames"].values()}),
            })
            for kind in ("wd", "yolo", "sam"):
                totals["loads"][kind] += metrics.loads[kind]
                totals["inputs"][kind] += metrics.inputs[kind]
                totals["calls"][kind] += metrics.calls[kind]
            for source, count in geometry.items():
                totals["geometry_attempts"][source] = totals["geometry_attempts"].get(source, 0) + count
        unique_keys = 0
        with store.transaction() as db:
            unique_keys = db.execute(
                "SELECT COUNT(DISTINCT computation_key) FROM artifacts").fetchone()[0]
        return {
            "schema_version": 1,
            "path": "CandidateExecutor.run (per variant, frames inside variant)",
            "frames": frames,
            "variants": rows,
            "summary": {
                "runs": len(rows),
                "frames_decoded": CountingExecutor.decoded,
                "model_loads_proxy": totals["loads"],
                "hook_inputs": totals["inputs"],
                "hook_calls": totals["calls"],
                "geometry_attempts": totals["geometry_attempts"],
                "unique_artifact_computation_keys": unique_keys,
            },
            "note": "Loads are a proxy: each new PersistentCalculator session that invokes a "
                    "replaced loader hook is counted once. Historical real-weight pilot #3177 "
                    "is separate and not reproduced by this fixture.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run_baseline()
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
