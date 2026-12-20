"""Offline CPU worker. JSON input comes from Manager, never from a shell."""

import json
import sys
from pathlib import Path

import torch

from .configs import DetectorConfig
from .region_tagging import RegionTagger
from .regions import (
    canonical_image,
    prepare_region_view,
    rectangle_geometry,
    sha256_file,
)
from .sam_config import RegionViewConfig
from .tagger_resources import load_tagger


def run(job):
    torch.set_num_threads(3)
    if sha256_file(job["path"]) != job["digest"]:
        raise ValueError("Исходник изменился")
    image, _ = canonical_image(job["path"])
    model, labels, transform, _ = load_tagger(
        job["profile"], Path(job["models"]), allow_download=False
    )
    wd = RegionTagger(model, transform, labels, torch.device("cpu"))
    rules = DetectorConfig("bbox", "", **job["rules"])
    views, crops = [], []
    with image:
        for i, item in enumerate(job["items"]):
            geometry = rectangle_geometry(
                job["digest"], "bbox", i, image.size, item["bbox"]
            )
            config = RegionViewConfig(
                padding_unit="percent",
                padding_value=item["padding"],
                edge_policy="redistribute",
            )
            crop, view = prepare_region_view(image, geometry, config)
            crops.append(crop)
            views.append(view)
    raw = wd.score_batch(crops)
    filtered = wd.filter_scores(raw, rules)
    identity = wd.identity()
    identity.pop("labels")
    return {
        "model": identity,
        "views": views,
        "scores": [
            {k: row[k] for k in ("general", "character", "ratings")} for row in raw
        ],
        "tags": [{**row["general"], **row["character"]} for row in filtered],
    }


if __name__ == "__main__":
    result = run(json.load(sys.stdin))
    Path(sys.argv[1]).write_text(
        json.dumps(result, default=float, allow_nan=False), encoding="utf8"
    )
