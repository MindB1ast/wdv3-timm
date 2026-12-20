"""CUDA-only callbacks for the persistent stage publisher."""

import csv
import math
from pathlib import Path

from audit.remote_cuda import require
from audit.remote_cuda_groups import cuda_device
from Scripts.regions import rectangle_geometry
from Scripts.inference_plan import pixel_identity


def verify_forward(module, inputs, output):
    cuda_device(next(module.parameters()).device)
    cuda_device(inputs[0].device)
    cuda_device(output.device)


def verify_detector(network, results):
    cuda_device(network.predictor.device)
    cuda_device(next(network.model.parameters()).device)
    require(len(results) == 1 and results[0].boxes is not None, "missing_detection")
    cuda_device(results[0].boxes.data.device)


def dictionary(path, labels):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([r["name"] for r in rows] == labels.names and rows
            and len(set(labels.names)) == len(rows), "dictionary_order")
    categories = {}
    for code, name, indices in (("0", "general", labels.general),
                                ("4", "character", labels.character), ("9", "ratings", labels.rating)):
        require([i for i, r in enumerate(rows) if r["category"] == code] == list(indices),
                "dictionary_categories")
        categories[name] = [labels.names[i] for i in indices]
    require(sum(map(len, categories.values())) == len(rows), "dictionary_incomplete")
    return categories


def scores(row, categories):
    result = {}
    for category, names in categories.items():
        require(set(row[category]) == set(names), "score_names")
        result[category] = {name: float(row[category][name]) for name in names}
        require(all(math.isfinite(x) and 0 <= x <= 1 for x in result[category].values()),
                "score_range")
    return result


class Model:
    def __init__(self, spec, check, meter):
        self.spec, self.check, self.meter = spec, check, meter
        self.path = Path(spec["local_path"])
        self.network = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.network is not None:
            self.network.to("cpu")

    def __call__(self, images, source=None):
        self.check()
        result = self._wd(images) if source is None else self._yolo(images, source)
        self.check()
        return result

    def _load_wd(self):
        import torch
        from Scripts.region_tagging import RegionTagger
        from Scripts.tagger_resources import load_tagger

        self.network, labels, transform, _ = load_tagger(
            self.spec["model_id"], self.path.parent, allow_download=False, local_path=self.path)
        self.categories = dictionary(self.path / "selected_tags.csv", labels)
        self.tagger = RegionTagger(self.network.eval().to("cuda"), transform, labels, torch.device("cuda"))

    def _wd(self, images):
        if self.network is None:
            self.meter.debit("wd_load")
            self._load_wd()
        self.check()

        def before(module, inputs):
            cuda_device(next(module.parameters()).device)
            cuda_device(inputs[0].device)
            self.meter.debit("wd_inference")

        with (self.network.register_forward_pre_hook(before),
              self.network.register_forward_hook(verify_forward)):
            rows = self.tagger.score_batch(images)
        require(len(rows) == len(images), "wd_forward")
        return [scores(row, self.categories) for row in rows]

    def _load_yolo(self):
        from Scripts.model import load_yolo_model

        self.network = load_yolo_model(str(self.path), self.path.parent, allow_download=False)

    def _yolo(self, image, source):
        if self.network is None:
            self.meter.debit("yolo_load")
            self._load_yolo()
        self.check()

        def before(module, inputs):
            cuda_device(next(module.parameters()).device)
            cuda_device(inputs[0].device)
            # AutoBackend.warmup calls its own forward directly, then the
            # original underlying PyTorch module, before done_warmup is set.
            phase = "yolo_inference" if self.network.predictor.done_warmup else "yolo_warmup"
            self.meter.debit(phase)

        with self.network.model.register_forward_pre_hook(before):
            results = self.network(image, conf=source["confidence"], classes=source["classes"],
                                   device="cuda:0", verbose=False)
        verify_detector(self.network, results)
        boxes = results[0].boxes
        rows = []
        identity = pixel_identity(image)
        for i, box in enumerate(boxes):
            geometry = rectangle_geometry(identity, source["name"], i, image.size, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            require(source["confidence"] <= confidence <= 1, "detection_confidence")
            label = int(box.cls[0])
            require(label >= 0 and (source["classes"] is None or label in source["classes"]),
                    "detection_class")
            rows.append(dict(region_id=i, bbox=geometry["bbox"], class_id=label,
                             confidence=confidence))
        return {"regions": rows}
