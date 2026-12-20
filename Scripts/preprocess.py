"""Consistent regional tag filtering and JSON results."""

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .configs import DetectorConfig
from .tag_rules import GLOBAL_EXCLUDED_REGION_TAGS as GLOBAL_EXCLUDED_REGION_TAGS, composition_tags
from .tag_utils import format_result, normalized_scores, parse_tags, source_owners, rule_matcher
from .types import (CATEGORIES, Category, DetailedResult, MergedResult,
                    PathInput, Provenance, Score, Scores, TagInput,
                    WDTagResult)


def process_tags(tags_dict: Mapping[str, Score], tags_to_remove: TagInput) -> Scores:
    """Remove tags using the same canonical names as configuration inputs."""
    blocked = set(parse_tags(tags_to_remove))
    return {tag: score for tag, score in normalized_scores(tags_dict).items() if tag not in blocked}


@dataclass(frozen=True)
class _MergePolicy:
    """Restrictions and provenance for one source of merged evidence."""

    removed: TagInput = ()
    confirmation: TagInput = ()
    full_tags: TagInput = ()
    provenance: Provenance | None = None


def _merge_source(
    output: WDTagResult, category: Category, scores: Mapping[str, Score],
    source: str, policy: _MergePolicy = _MergePolicy(),
) -> None:
    """Merge one category using independent source policy."""
    blocked = set(parse_tags(policy.removed))
    conditional = set(parse_tags(policy.confirmation))
    for tag, score in normalized_scores(scores).items():
        if tag in blocked or (tag in conditional and tag not in (policy.full_tags or ())):
            continue
        if tag not in output[category] or score > output[category][tag]:
            output[category][tag] = score
            provenance = output.setdefault("provenance", {})
            provenance[tag] = copy.deepcopy(
                (policy.provenance or {}).get(tag, {"source": source, "model_score": score})
            )
            if source != "full" and provenance[tag]["source"] == "manual_rule":
                provenance[tag]["region_source"] = source


def merge_tags_from_regions(
    image_result: DetailedResult, detectors: Sequence[DetectorConfig],
) -> WDTagResult:
    """Union active exclusions; merge scores without mutating source evidence."""
    configs = {detector.name: detector for detector in detectors}
    candidates = set(image_result['full_image']['general']) | set(image_result['full_image']['character'])
    for rows in image_result['detectors'].values():
        for row in rows:
            candidates.update(row['general'])
            candidates.update(row['character'])
    owners = source_owners(detectors, candidates)
    full = image_result["full_image"]
    full_tags = set(normalized_scores(full["general"])) | set(normalized_scores(full["character"]))
    excluded: set[str] = set()
    for name, regions in image_result["detectors"].items():
        if regions and name in configs:
            matcher = rule_matcher(configs[name], 'remove_tags_from_full')
            excluded.update(t for t in full_tags if t in matcher)
    output: WDTagResult = {
        "general": {},
        "character": {},
        "ratings": copy.deepcopy(full["ratings"]),
        "provenance": {},
        "caption": "",
        "taglist": "",
    }
    for category in CATEGORIES:
        _merge_source(
            output,
            category,
            full[category],
            "full",
            _MergePolicy(removed=excluded | set(owners), provenance=full.get("provenance")),
        )
    for name, regions in sorted(image_result["detectors"].items()):
        if name not in configs:
            continue
        detector = configs[name]
        for region in sorted(regions, key=lambda row: row.get("region_id", 0)):
            for category in CATEGORIES:
                removed = rule_matcher(detector, 'remove_tags_from_region')
                blocked = {t for t in region[category] if t in removed}
                blocked.update(tag for tag, names in owners.items() if name not in names)
                allowed = rule_matcher(detector, 'allowed_tags')
                if allowed:
                    blocked.update(t for t in region[category] if t not in allowed)
                if category == "general" or detector.full_image_only_tags is not None or detector.full_image_only_tags_regex:
                    composition = rule_matcher(detector, 'full_image_only_tags', composition_tags(detector))
                    blocked.update(t for t in region[category] if t in composition)
                _merge_source(
                    output,
                    category,
                    region[category],
                    f"{name}:{region.get('region_id', 0)}",
                    _MergePolicy(
                        removed=blocked,
                        confirmation=[t for t in region[category] if t in rule_matcher(detector, 'exclude_from_region')],
                        full_tags=full_tags,
                        provenance=region.get("provenance"),
                    ),
                )
    return format_result(output)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder for the NumPy float32 scores returned by tagging."""

    def default(self, o):
        """Serialize NumPy float32 scores; delegate other values to JSON."""
        # NumPy 1.26 stubs spell this runtime class as a generic alias.
        if isinstance(o, np.float32):  # pyright: ignore[reportArgumentType]
            return float(o)
        return json.JSONEncoder.default(self, o)


# Сохранение в Json результатов
def save_results_to_json(
    results: Sequence[DetailedResult] | Sequence[MergedResult], output_file: PathInput,
) -> None:
    """Write detailed or merged results using the NumPy-aware JSON encoder."""
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"Результаты сохранены в {output_file}")
