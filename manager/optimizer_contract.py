"""Validated optimizer contract: profile, data snapshot, hypothesis, search bounds, metric, budget.

Only the Python standard library is imported: the Manager may load this module without
model, image or web dependencies. Nothing here reads dataset files, loads models or
starts a candidate. Invalid plans and changes are rejected before any computation.
"""

import copy
import hashlib
import json
import math
import re

from Scripts.metric_math import METRIC_EPSILON, METRIC_POLICY_VERSION

SCHEMA_VERSION = 1

METRIC_DIRECTIONS = {
    "Precision": "maximize",
    "Recall": "maximize",
    "F1-score": "maximize",
    "TP": "maximize",
    "FP": "minimize",
    "FN": "minimize",
}

TAG_RULE_FIELDS = (
    "remove_tags_from_full",
    "remove_tags_from_region",
    "exclude_from_region",
    "only_from_source",
    "allowed_tags",
    "full_image_only_tags",
)
REGEX_RULE_FIELDS = tuple(name + "_regex" for name in TAG_RULE_FIELDS)
ADD_RULE_FIELD = "add_tags_to_region"
THRESHOLD_RULE_FIELDS = ("region_gen_threshold", "region_char_threshold")
RULE_FIELDS = TAG_RULE_FIELDS + REGEX_RULE_FIELDS + (ADD_RULE_FIELD,) + THRESHOLD_RULE_FIELDS
CHANGEABLE_RULE_FIELDS = TAG_RULE_FIELDS + REGEX_RULE_FIELDS + (ADD_RULE_FIELD,)

OPERATIONS = (
    "set_full_threshold",
    "set_region_threshold",
    "set_rule_tags",
    "set_padding",
    "set_view_mode",
    "set_confidence",
    "set_classes",
    "set_sam_query",
    "set_enabled",
)

# name -> (kind, domain minimum, domain maximum)
RANGE_FIELDS = {
    "threshold": ("float", 0.0, 1.0),
    "confidence": ("float", 0.0, 1.0),
    "mask_threshold": ("float", 0.0, 1.0),
    "padding_px": ("float", 0.0, None),
    "padding_fraction": ("float", 0.0, None),
    "padding_percent": ("float", 0.0, None),
    "min_mask_area_px": ("int", 1, None),
    "max_regions": ("int", 1, None),
}

VERSION_FIELDS = ("models", "rules", "code", "metric_policy")

LABEL_STATUSES = ("verified", "unverified", "prediction", "none")
VIEW_FIELDS = ("mode", "padding_unit", "padding_value", "background_rgb", "edge_policy")
WD_VIEW_FIELDS = ("edge_policy", "padding_unit", "padding_value", "background_rgb")

HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """The optimizer plan or candidate violates the contract and must not be executed."""


def canonical(value):
    """Deterministic JSON text used for digests and stored bodies."""
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Значение должно быть JSON-совместимым: {exc}") from None


def digest(value):
    """SHA-256 of deterministic JSON text."""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _object(value, path):
    if not isinstance(value, dict):
        raise ContractError(f"{path}: ожидался объект")
    return value


def _keys(value, path, required=(), optional=()):
    _object(value, path)
    allowed = set(required) | set(optional)
    missing = [key for key in required if key not in value]
    if missing:
        raise ContractError(
            f"{path}: неполное описание, отсутствуют обязательные поля: {', '.join(missing)}"
        )
    extra = sorted(str(key) for key in value if key not in allowed)
    if extra:
        raise ContractError(f"{path}: неизвестные поля: {', '.join(extra)}")
    return value


def _schema(value, path):
    if type(value) is not int or value != SCHEMA_VERSION:
        raise ContractError(
            f"{path}.schema_version: поддерживается только версия {SCHEMA_VERSION}"
        )


def _string(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{path}: ожидалась непустая строка")
    if "\x00" in value:
        raise ContractError(f"{path}: недопустимый символ")
    return value


def _text(value, path):
    if not isinstance(value, str):
        raise ContractError(f"{path}: ожидалась строка")
    if "\x00" in value:
        raise ContractError(f"{path}: недопустимый символ")
    return value


def _bool(value, path):
    if type(value) is not bool:
        raise ContractError(f"{path}: ожидалось true или false")
    return value


def _number(value, path, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{path}: ожидалось число")
    value = float(value)
    if not math.isfinite(value):
        raise ContractError(f"{path}: число должно быть конечным")
    if (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        bounds = (
            f"[{minimum}, {maximum}]"
            if maximum is not None
            else f">= {minimum}"
            if minimum is not None
            else ""
        )
        raise ContractError(f"{path}: значение {value} вне диапазона {bounds}".strip())
    return value


def _integer(value, path, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{path}: ожидалось целое число")
    if (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        bounds = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ContractError(f"{path}: значение {value} вне диапазона {bounds}")
    return value


def _probability(value, path):
    return _number(value, path, 0.0, 1.0)


def _hex(value, path):
    text = _string(value, path)
    if not HEX64.fullmatch(text):
        raise ContractError(f"{path}: ожидался SHA-256 из 64 шестнадцатеричных символов")
    return text


def _json_value(value, path):
    if value is None:
        return None
    if isinstance(value, str):
        if "\x00" in value:
            raise ContractError(f"{path}: недопустимый символ")
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{path}: число должно быть конечным")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ContractError(f"{path}: ключи объекта должны быть непустыми строками")
            result[key] = _json_value(item, f"{path}.{key}")
        return result
    raise ContractError(f"{path}: значение не является JSON-совместимым")


def _json_object(value, path):
    if value is None:
        return {}
    _object(value, path)
    return _json_value(value, path)


def _tag(value, path):
    text = _string(value, path)
    if any(character in text for character in ",\r\n"):
        raise ContractError(f"{path}: тег не может содержать запятую или перевод строки")
    # Same canonical form as Scripts.tag_names.canonical_tag.
    return text.strip().replace(" ", "_")


def _tags(value, path):
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{path}: ожидался список тегов")
    result = [
        _tag(item, f"{path}[{index}]") for index, item in enumerate(value)
    ]
    return list(dict.fromkeys(result))


def _regexes(value, path):
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{path}: ожидался список регулярных выражений")
    result = []
    for index, item in enumerate(value):
        pattern = _string(item, f"{path}[{index}]")
        if any(character in pattern for character in "\r\n"):
            raise ContractError(f"{path}[{index}]: шаблон должен быть одной строкой")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ContractError(
                f"{path}[{index}]: ошибочное регулярное выражение: {exc}"
            ) from None
        result.append(pattern)
    return list(dict.fromkeys(result))


def _scores(value, path):
    if value is None:
        return {}
    _object(value, path)
    result = {}
    for name, score in value.items():
        result[_tag(name, f"{path}.{name}")] = _probability(
            score, f"{path}.{name}"
        )
    return result


def _names(value, path, allowed=None):
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{path}: ожидался список строк")
    result = []
    for index, item in enumerate(value):
        name = _string(item, f"{path}[{index}]")
        if allowed is not None and name not in allowed:
            raise ContractError(f"{path}[{index}]: неизвестное значение {name!r}")
        result.append(name)
    if len(set(result)) != len(result):
        raise ContractError(f"{path}: повторяющиеся значения")
    return result


def _classes(value, path, *, allow_empty=False):
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{path}: ожидался список классов")
    if not value and not allow_empty:
        raise ContractError(f"{path}: список классов не может быть пустым")
    result = []
    for index, item in enumerate(value):
        result.append(_integer(item, f"{path}[{index}]", minimum=0))
    if len(set(result)) != len(result):
        raise ContractError(f"{path}: повторяющиеся классы")
    return result


def _view(value, path, *, wd=False):
    if value is None:
        value = {}
    if wd:
        _keys(value, path, (), WD_VIEW_FIELDS)
        edge = value.get("edge_policy", "redistribute")
        if edge != "redistribute":
            raise ContractError(
                f"{path}.edge_policy: wd_view поддерживает только redistribute"
            )
        mode = "bbox"
        allowed_units = ("px", "percent")
    else:
        _keys(value, path, (), VIEW_FIELDS)
        mode = value.get("mode", "bbox")
        if mode not in ("mask", "bbox"):
            raise ContractError(f"{path}.mode: ожидалось mask или bbox")
        edge = value.get("edge_policy", "clip")
        if edge not in ("clip", "redistribute"):
            raise ContractError(f"{path}.edge_policy: ожидалось clip или redistribute")
        allowed_units = ("px", "fraction") if edge == "clip" else ("px", "percent")
    unit = value.get("padding_unit", "px")
    if unit not in allowed_units:
        raise ContractError(
            f"{path}.padding_unit: единица {unit!r} недопустима для edge_policy={edge!r}; "
            f"разрешены {', '.join(allowed_units)}"
        )
    padding_value = _number(
        value.get("padding_value", 0.0), f"{path}.padding_value", minimum=0.0
    )
    rgb = value.get("background_rgb", (255, 255, 255))
    if (
        not isinstance(rgb, (list, tuple))
        or len(rgb) != 3
        or any(type(channel) is not int or not 0 <= channel <= 255 for channel in rgb)
    ):
        raise ContractError(f"{path}.background_rgb: ожидались три целых числа 0..255")
    rgb = [rgb[0], rgb[1], rgb[2]]
    if wd:
        return {
            "edge_policy": edge,
            "padding_unit": unit,
            "padding_value": padding_value,
            "background_rgb": rgb,
        }
    return {
        "mode": mode,
        "padding_unit": unit,
        "padding_value": padding_value,
        "background_rgb": rgb,
        "edge_policy": edge,
    }


def _rules(value, path):
    if value is None:
        value = {}
    _keys(value, path, (), RULE_FIELDS)
    result = {}
    for name in THRESHOLD_RULE_FIELDS:
        raw = value.get(name)
        result[name] = None if raw is None else _probability(raw, f"{path}.{name}")
    for name in TAG_RULE_FIELDS:
        result[name] = _tags(value.get(name), f"{path}.{name}")
    for name in REGEX_RULE_FIELDS:
        result[name] = _regexes(value.get(name), f"{path}.{name}")
    result[ADD_RULE_FIELD] = _scores(value.get(ADD_RULE_FIELD), f"{path}.{ADD_RULE_FIELD}")
    return result


def _tagger(value, path):
    _keys(
        value,
        path,
        ("model",),
        ("weights_sha256", "labels_sha256", "preprocess"),
    )
    result = {
        "model": _string(value["model"], f"{path}.model"),
        "weights_sha256": None,
        "labels_sha256": None,
        "preprocess": _json_object(value.get("preprocess"), f"{path}.preprocess"),
    }
    for name in ("weights_sha256", "labels_sha256"):
        if value.get(name) is not None:
            result[name] = _hex(value[name], f"{path}.{name}")
    return result


def _full(value, path):
    _keys(
        value,
        path,
        ("gen_threshold", "char_threshold"),
        ("remove_tags", "add_tags", "remove_tags_regex"),
    )
    return {
        "gen_threshold": _probability(value["gen_threshold"], f"{path}.gen_threshold"),
        "char_threshold": _probability(value["char_threshold"], f"{path}.char_threshold"),
        "remove_tags": _tags(value.get("remove_tags"), f"{path}.remove_tags"),
        "add_tags": _tags(value.get("add_tags"), f"{path}.add_tags"),
        "remove_tags_regex": _regexes(
            value.get("remove_tags_regex"), f"{path}.remove_tags_regex"
        ),
    }


def _detector(value, path, names):
    if not isinstance(value, dict):
        raise ContractError(f"{path}: ожидался объект")
    kind = value.get("kind")
    if kind not in ("yolo", "sam"):
        raise ContractError(f"{path}.kind: неизвестный тип детектора {kind!r}")
    if kind == "yolo":
        _keys(
            value,
            path,
            ("name", "kind", "model_path", "confidence", "classes"),
            ("model_sha256", "enabled", "rules", "wd_view"),
        )
        name = _string(value["name"], f"{path}.name")
        if name in names:
            raise ContractError(f"{path}.name: повторяющееся имя детектора {name!r}")
        model_sha = value.get("model_sha256")
        result = {
            "name": name,
            "kind": "yolo",
            "enabled": _bool(value.get("enabled", True), f"{path}.enabled"),
            "model_path": _string(value["model_path"], f"{path}.model_path"),
            "model_sha256": (
                None if model_sha is None else _hex(model_sha, f"{path}.model_sha256")
            ),
            "confidence": _probability(value["confidence"], f"{path}.confidence"),
            "classes": _classes(value["classes"], f"{path}.classes"),
            "rules": _rules(value.get("rules"), f"{path}.rules"),
            "wd_view": _view(value.get("wd_view"), f"{path}.wd_view", wd=True),
        }
    else:
        _keys(
            value,
            path,
            (
                "name",
                "kind",
                "prompt",
                "confidence",
                "mask_threshold",
                "min_mask_area_px",
                "max_regions",
            ),
            ("enabled", "rules", "view"),
        )
        name = _string(value["name"], f"{path}.name")
        if name in names:
            raise ContractError(f"{path}.name: повторяющееся имя детектора {name!r}")
        result = {
            "name": name,
            "kind": "sam",
            "enabled": _bool(value.get("enabled", True), f"{path}.enabled"),
            "prompt": _string(value["prompt"], f"{path}.prompt"),
            "confidence": _probability(value["confidence"], f"{path}.confidence"),
            "mask_threshold": _probability(
                value["mask_threshold"], f"{path}.mask_threshold"
            ),
            "min_mask_area_px": _integer(
                value["min_mask_area_px"], f"{path}.min_mask_area_px", minimum=1
            ),
            "max_regions": _integer(
                value["max_regions"], f"{path}.max_regions", minimum=1
            ),
            "rules": _rules(value.get("rules"), f"{path}.rules"),
            "view": _view(value.get("view"), f"{path}.view"),
        }
    names.add(name)
    return result


def validate_profile(profile):
    """Normalise and validate a versioned tagging profile (WD + YOLO + SAM)."""
    _keys(
        profile,
        "profile",
        ("schema_version", "name", "tagger", "full", "detectors"),
        ("description", "metadata"),
    )
    _schema(profile["schema_version"], "profile")
    _text(profile.get("description", ""), "profile.description")
    if not isinstance(profile["detectors"], (list, tuple)):
        raise ContractError("profile.detectors: ожидался список детекторов")
    names = set()
    detectors = []
    for index, detector in enumerate(profile["detectors"]):
        detectors.append(_detector(detector, f"profile.detectors[{index}]", names))
    return {
        "schema_version": SCHEMA_VERSION,
        "name": _string(profile["name"], "profile.name"),
        "description": profile.get("description", ""),
        "tagger": _tagger(profile["tagger"], "profile.tagger"),
        "full": _full(profile["full"], "profile.full"),
        "detectors": detectors,
        "metadata": _json_object(profile.get("metadata"), "profile.metadata"),
    }


def profile_digest(profile):
    return digest(validate_profile(profile))


def validate_snapshot(snapshot):
    """Normalise and validate a data snapshot with unique frame identities and digests."""
    _keys(
        snapshot,
        "snapshot",
        ("schema_version", "frames"),
        ("name", "vocabulary_sha256", "metadata"),
    )
    _schema(snapshot["schema_version"], "snapshot")
    if not isinstance(snapshot["frames"], (list, tuple)) or not snapshot["frames"]:
        raise ContractError("snapshot.frames: снимок данных пуст или не является списком")
    vocabulary = snapshot.get("vocabulary_sha256")
    frames = []
    seen = set()
    for index, item in enumerate(snapshot["frames"]):
        path = f"snapshot.frames[{index}]"
        _keys(
            item,
            path,
            ("id", "image_sha256", "label_status"),
            ("label_sha256", "evidence", "width", "height", "group", "pixel_sha256"),
        )
        frame_id = _string(item["id"], f"{path}.id")
        if (
            "\\" in frame_id
            or frame_id.startswith("/")
            or any(part in ("", ".", "..") for part in frame_id.split("/"))
        ):
            raise ContractError(
                f"{path}.id: идентификатор кадра должен быть относительным POSIX-путём"
            )
        if frame_id in seen:
            raise ContractError(
                f"{path}.id: повторяющийся идентификатор кадра {frame_id!r}"
            )
        seen.add(frame_id)
        image_sha = _hex(item["image_sha256"], f"{path}.image_sha256")
        label_status = item["label_status"]
        if label_status not in LABEL_STATUSES:
            raise ContractError(
                f"{path}.label_status: ожидалось одно из {', '.join(LABEL_STATUSES)}"
            )
        label_sha = item.get("label_sha256")
        if label_status == "none":
            if label_sha is not None:
                raise ContractError(
                    f"{path}.label_sha256: при label_status=none хеш подписи не указывается"
                )
            label_sha = None
        else:
            label_sha = _hex(label_sha, f"{path}.label_sha256")
        evidence = item.get("evidence")
        if evidence is None:
            evidence = {}
        _object(evidence, f"{path}.evidence")
        evidence = {
            _string(name, f"{path}.evidence"): _hex(
                sha, f"{path}.evidence.{name}"
            )
            for name, sha in evidence.items()
        }
        width, height = item.get("width"), item.get("height")
        if (width is None) != (height is None):
            raise ContractError(f"{path}: width и height указываются вместе")
        if width is not None:
            width = _integer(width, f"{path}.width", minimum=1)
            height = _integer(height, f"{path}.height", minimum=1)
        group = item.get("group")
        if group is not None:
            group = _string(group, f"{path}.group")
        frames.append(
            {
                "id": frame_id,
                "image_sha256": image_sha,
                "label_status": label_status,
                "label_sha256": label_sha,
                "evidence": evidence,
                "width": width,
                "height": height,
                "group": group,
            }
        )
        if "pixel_sha256" in item:
            frames[-1]["pixel_sha256"] = _hex(item["pixel_sha256"], f"{path}.pixel_sha256")
    return {
        "schema_version": SCHEMA_VERSION,
        "name": _text(snapshot.get("name", ""), "snapshot.name"),
        "frames": frames,
        "vocabulary_sha256": (
            None if vocabulary is None else _hex(vocabulary, "snapshot.vocabulary_sha256")
        ),
        "metadata": _json_object(snapshot.get("metadata"), "snapshot.metadata"),
    }


def snapshot_digest(snapshot):
    return digest(validate_snapshot(snapshot))


def validate_bounds(bounds):
    """Normalise and validate the allowed search space."""
    _keys(
        bounds,
        "bounds",
        ("schema_version", "operations", "detectors", "fields", "classes", "ranges"),
    )
    _schema(bounds["schema_version"], "bounds")
    operations = _names(bounds["operations"], "bounds.operations", allowed=OPERATIONS)
    if not operations:
        raise ContractError("bounds.operations: список разрешённых операций пуст")
    detectors = _names(bounds["detectors"], "bounds.detectors")
    fields = _names(
        bounds["fields"], "bounds.fields", allowed=CHANGEABLE_RULE_FIELDS
    )
    classes = _classes(bounds["classes"], "bounds.classes", allow_empty=True)
    raw_ranges = bounds["ranges"]
    _keys(
        raw_ranges,
        "bounds.ranges",
        tuple(RANGE_FIELDS),
    )
    ranges = {}
    for name, (kind, domain_min, domain_max) in RANGE_FIELDS.items():
        path = f"bounds.ranges.{name}"
        item = _keys(raw_ranges[name], path, ("min", "max"))
        if kind == "int":
            low = _integer(item["min"], f"{path}.min", minimum=domain_min)
            high = _integer(item["max"], f"{path}.max", minimum=domain_min)
        else:
            low = _number(item["min"], f"{path}.min", minimum=domain_min)
            high = _number(item["max"], f"{path}.max", minimum=domain_min)
        if domain_max is not None and high > domain_max:
            raise ContractError(f"{path}: верхняя граница вне допустимого диапазона")
        if low > high:
            raise ContractError(f"{path}: нижняя граница больше верхней")
        ranges[name] = {"min": low, "max": high}
    return {
        "schema_version": SCHEMA_VERSION,
        "operations": operations,
        "detectors": detectors,
        "fields": fields,
        "classes": classes,
        "ranges": ranges,
    }


def validate_metric(metric):
    """Normalise and validate the comparison and degradation policy."""
    _keys(
        metric,
        "metric",
        (
            "schema_version",
            "metric",
            "direction",
            "epsilon",
            "policy_version",
            "min_coverage",
            "min_samples",
            "min_improvement",
            "allowed_regressions",
        ),
    )
    _schema(metric["schema_version"], "metric")
    name = _string(metric["metric"], "metric.metric")
    if name not in METRIC_DIRECTIONS:
        raise ContractError(f"metric.metric: неизвестная метрика {name!r}")
    direction = _string(metric["direction"], "metric.direction")
    if direction != METRIC_DIRECTIONS[name]:
        raise ContractError(
            f"metric.direction: для метрики {name} ожидалось {METRIC_DIRECTIONS[name]}"
        )
    epsilon = _number(metric["epsilon"], "metric.epsilon", minimum=0.0)
    if epsilon != METRIC_EPSILON:
        raise ContractError(
            f"metric.epsilon: поддерживается только {METRIC_EPSILON:g}"
        )
    policy = _string(metric["policy_version"], "metric.policy_version")
    if policy != METRIC_POLICY_VERSION:
        raise ContractError(
            f"metric.policy_version: поддерживается только {METRIC_POLICY_VERSION}"
        )
    min_coverage = _number(metric["min_coverage"], "metric.min_coverage")
    if not 0.0 < min_coverage <= 1.0:
        raise ContractError("metric.min_coverage: значение вне диапазона (0, 1]")
    min_samples = _integer(metric["min_samples"], "metric.min_samples", minimum=1)
    min_improvement = _number(
        metric["min_improvement"], "metric.min_improvement", minimum=0.0
    )
    regressions = _object(metric["allowed_regressions"], "metric.allowed_regressions")
    allowed = {}
    for key, value in regressions.items():
        if key not in METRIC_DIRECTIONS:
            raise ContractError(
                f"metric.allowed_regressions: неизвестная метрика {key!r}"
            )
        allowed[key] = _number(
            value, f"metric.allowed_regressions.{key}", minimum=0.0
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "metric": name,
        "direction": direction,
        "epsilon": epsilon,
        "policy_version": policy,
        "min_coverage": min_coverage,
        "min_samples": min_samples,
        "min_improvement": min_improvement,
        "allowed_regressions": allowed,
    }


def validate_budget(budget):
    """Normalise and validate the run budget."""
    _keys(
        budget,
        "budget",
        (
            "schema_version",
            "max_candidates",
            "max_attempts",
            "max_seconds",
            "max_cost",
        ),
    )
    _schema(budget["schema_version"], "budget")
    max_candidates = _integer(
        budget["max_candidates"], "budget.max_candidates", minimum=1
    )
    max_attempts = _integer(budget["max_attempts"], "budget.max_attempts", minimum=1)
    max_seconds = _number(budget["max_seconds"], "budget.max_seconds")
    if max_seconds <= 0:
        raise ContractError("budget.max_seconds: значение вне диапазона > 0")
    max_cost = _number(budget["max_cost"], "budget.max_cost", minimum=0.0)
    return {
        "schema_version": SCHEMA_VERSION,
        "max_candidates": max_candidates,
        "max_attempts": max_attempts,
        "max_seconds": max_seconds,
        "max_cost": max_cost,
    }


def _ranged(value, bounds, range_name, path, *, integer=False):
    limits = bounds["ranges"][range_name]
    if integer:
        number = _integer(value, path, minimum=1)
    else:
        number = _number(value, path)
    if number < limits["min"] or number > limits["max"]:
        raise ContractError(
            f"{path}: значение {number} вне диапазона [{limits['min']}, {limits['max']}]"
        )
    return number


def _operation(op, bounds, index=None):
    path = f"changes[{index}]" if index is not None else "operation"
    _object(op, path)
    name = op.get("op")
    if not isinstance(name, str) or name not in OPERATIONS:
        raise ContractError(f"{path}.op: неизвестная операция {name!r}")
    if name not in bounds["operations"]:
        raise ContractError(
            f"{path}.op: операция {name} не разрешена границами поиска"
        )

    def target_detector():
        detector = _string(op.get("detector"), f"{path}.detector")
        if detector not in bounds["detectors"]:
            raise ContractError(
                f"{path}.detector: детектор {detector!r} не разрешён границами поиска"
            )
        return detector

    if name == "set_full_threshold":
        _keys(op, path, ("op", "category", "value"))
        category = op["category"]
        if category not in ("general", "character"):
            raise ContractError(f"{path}.category: ожидалось general или character")
        value = _ranged(op["value"], bounds, "threshold", f"{path}.value")
        return {"op": name, "category": category, "value": value}

    if name == "set_region_threshold":
        _keys(op, path, ("op", "detector", "category", "value"))
        detector = target_detector()
        category = op["category"]
        if category not in ("general", "character"):
            raise ContractError(f"{path}.category: ожидалось general или character")
        value = _ranged(op["value"], bounds, "threshold", f"{path}.value")
        return {"op": name, "detector": detector, "category": category, "value": value}

    if name == "set_rule_tags":
        _keys(op, path, ("op", "detector", "field", "value"))
        detector = target_detector()
        field = _string(op["field"], f"{path}.field")
        if field not in CHANGEABLE_RULE_FIELDS:
            raise ContractError(f"{path}.field: неизвестное поле правил {field!r}")
        if field not in bounds["fields"]:
            raise ContractError(
                f"{path}.field: поле {field} не разрешено границами поиска"
            )
        if field == ADD_RULE_FIELD:
            value = _scores(op["value"], f"{path}.value")
        elif field in REGEX_RULE_FIELDS:
            value = _regexes(op["value"], f"{path}.value")
        else:
            value = _tags(op["value"], f"{path}.value")
        return {"op": name, "detector": detector, "field": field, "value": value}

    if name == "set_padding":
        _keys(op, path, ("op", "detector", "view", "unit", "value"))
        detector = target_detector()
        view = op["view"]
        if view not in ("view", "wd_view"):
            raise ContractError(f"{path}.view: ожидалось view или wd_view")
        unit = op["unit"]
        if unit not in ("px", "fraction", "percent"):
            raise ContractError(f"{path}.unit: ожидалось px, fraction или percent")
        value = _ranged(
            op["value"], bounds, f"padding_{unit}", f"{path}.value"
        )
        return {
            "op": name,
            "detector": detector,
            "view": view,
            "unit": unit,
            "value": value,
        }

    if name == "set_view_mode":
        _keys(op, path, ("op", "detector", "mode"))
        detector = target_detector()
        mode = op["mode"]
        if mode not in ("mask", "bbox"):
            raise ContractError(f"{path}.mode: ожидалось mask или bbox")
        return {"op": name, "detector": detector, "mode": mode}

    if name == "set_confidence":
        _keys(op, path, ("op", "detector", "value"))
        detector = target_detector()
        value = _ranged(op["value"], bounds, "confidence", f"{path}.value")
        return {"op": name, "detector": detector, "value": value}

    if name == "set_classes":
        _keys(op, path, ("op", "detector", "value"))
        detector = target_detector()
        classes = _classes(op["value"], f"{path}.value")
        bad = [item for item in classes if item not in bounds["classes"]]
        if bad:
            raise ContractError(
                f"{path}.value: классы не разрешены границами поиска: {bad}"
            )
        return {"op": name, "detector": detector, "value": classes}

    if name == "set_sam_query":
        _keys(
            op,
            path,
            ("op", "detector"),
            ("prompt", "mask_threshold", "min_mask_area_px", "max_regions"),
        )
        detector = target_detector()
        fields = [
            key
            for key in ("prompt", "mask_threshold", "min_mask_area_px", "max_regions")
            if key in op
        ]
        if not fields:
            raise ContractError(f"{path}: укажите хотя бы одно поле запроса SAM")
        result = {"op": name, "detector": detector}
        if "prompt" in op:
            result["prompt"] = _string(op["prompt"], f"{path}.prompt")
        if "mask_threshold" in op:
            result["mask_threshold"] = _ranged(
                op["mask_threshold"], bounds, "mask_threshold", f"{path}.mask_threshold"
            )
        if "min_mask_area_px" in op:
            result["min_mask_area_px"] = _ranged(
                op["min_mask_area_px"],
                bounds,
                "min_mask_area_px",
                f"{path}.min_mask_area_px",
                integer=True,
            )
        if "max_regions" in op:
            result["max_regions"] = _ranged(
                op["max_regions"],
                bounds,
                "max_regions",
                f"{path}.max_regions",
                integer=True,
            )
        return result

    _keys(op, path, ("op", "detector", "enabled"))
    detector = target_detector()
    enabled = _bool(op["enabled"], f"{path}.enabled")
    return {"op": name, "detector": detector, "enabled": enabled}


def validate_candidate(changes, bounds, profile=None):
    """Validate structured changes against search bounds (and optionally a profile)."""
    bounds = validate_bounds(bounds)
    if not isinstance(changes, (list, tuple)) or not changes:
        raise ContractError("changes: ожидался непустой список изменений")
    normalized = [
        _operation(op, bounds, index) for index, op in enumerate(changes)
    ]
    if profile is not None:
        apply_changes(profile, normalized)
    return normalized


def apply_changes(profile, changes):
    """Return a validated copy of profile with already validated changes applied."""
    result = validate_profile(profile)
    if not isinstance(changes, (list, tuple)):
        raise ContractError("changes: ожидался список изменений")
    detectors = {detector["name"]: detector for detector in result["detectors"]}
    for index, op in enumerate(changes):
        path = f"changes[{index}]"
        if not isinstance(op, dict) or op.get("op") not in OPERATIONS:
            raise ContractError(f"{path}.op: неизвестная операция")
        name = op["op"]
        if name == "set_full_threshold":
            field = (
                "gen_threshold"
                if op["category"] == "general"
                else "char_threshold"
            )
            result["full"][field] = float(op["value"])
            continue
        detector = detectors.get(op.get("detector"))
        if detector is None:
            raise ContractError(
                f"{path}.detector: детектор {op.get('detector')!r} отсутствует в профиле"
            )
        if name == "set_region_threshold":
            field = (
                "region_gen_threshold"
                if op["category"] == "general"
                else "region_char_threshold"
            )
            detector["rules"][field] = float(op["value"])
        elif name == "set_rule_tags":
            detector["rules"][op["field"]] = copy.deepcopy(op["value"])
        elif name == "set_padding":
            view_name = op["view"]
            if view_name == "wd_view" and detector["kind"] != "yolo":
                raise ContractError(
                    f"{path}.view: wd_view применим только к YOLO-детектору"
                )
            if view_name == "view" and detector["kind"] != "sam":
                raise ContractError(
                    f"{path}.view: view применим только к SAM-источнику"
                )
            detector[view_name]["padding_unit"] = op["unit"]
            detector[view_name]["padding_value"] = float(op["value"])
        elif name == "set_view_mode":
            if detector["kind"] != "sam":
                raise ContractError(
                    f"{path}.mode: режим view применим только к SAM-источнику"
                )
            detector["view"]["mode"] = op["mode"]
        elif name == "set_confidence":
            detector["confidence"] = float(op["value"])
        elif name == "set_classes":
            if detector["kind"] != "yolo":
                raise ContractError(
                    f"{path}.value: классы применимы только к YOLO-детектору"
                )
            detector["classes"] = list(op["value"])
        elif name == "set_sam_query":
            if detector["kind"] != "sam":
                raise ContractError(
                    f"{path}: запрос SAM применим только к SAM-источнику"
                )
            for key in ("prompt", "mask_threshold", "min_mask_area_px", "max_regions"):
                if key in op:
                    detector[key] = op[key]
        elif name == "set_enabled":
            detector["enabled"] = bool(op["enabled"])
    return validate_profile(result)


def _hypothesis(hypothesis, bounds, profile):
    _keys(
        hypothesis,
        "hypothesis",
        ("schema_version", "problem", "change", "targets", "expected_effect"),
        ("origin", "changes"),
    )
    _schema(hypothesis["schema_version"], "hypothesis")
    problem = _string(hypothesis["problem"], "hypothesis.problem")
    change = _string(hypothesis["change"], "hypothesis.change")
    targets = _keys(
        _object(hypothesis["targets"], "hypothesis.targets"),
        "hypothesis.targets",
        (),
        ("detectors", "tags"),
    )
    detectors = _tags(targets.get("detectors"), "hypothesis.targets.detectors")
    tags = _tags(targets.get("tags"), "hypothesis.targets.tags")
    if not detectors and not tags:
        raise ContractError(
            "hypothesis.targets: укажите затронутые детекторы или теги"
        )
    if profile is not None:
        known = {detector["name"] for detector in profile["detectors"]}
        unknown = [name for name in detectors if name not in known]
        if unknown:
            raise ContractError(
                "hypothesis.targets.detectors: детекторы отсутствуют в профиле: "
                + ", ".join(unknown)
            )
    expected_effect = _string(
        hypothesis["expected_effect"], "hypothesis.expected_effect"
    )
    origin = hypothesis.get("origin")
    if origin is not None:
        origin = _keys(origin, "hypothesis.origin", ("source", "version"), ("ref",))
        origin = {
            "source": _string(origin["source"], "hypothesis.origin.source"),
            "version": _string(origin["version"], "hypothesis.origin.version"),
            "ref": _text(origin.get("ref", ""), "hypothesis.origin.ref"),
        }
    changes = []
    if "changes" in hypothesis:
        if bounds is None:
            raise ContractError(
                "hypothesis.changes: для проверки изменений нужны границы поиска"
            )
        changes = validate_candidate(hypothesis["changes"], bounds, profile)
    return {
        "schema_version": SCHEMA_VERSION,
        "problem": problem,
        "change": change,
        "targets": {"detectors": detectors, "tags": tags},
        "expected_effect": expected_effect,
        "origin": origin,
        "changes": changes,
    }


def validate_hypothesis(hypothesis, bounds=None, profile=None):
    """Validate a structured hypothesis, optionally checking proposed changes."""
    if bounds is not None:
        bounds = validate_bounds(bounds)
    if profile is not None:
        profile = validate_profile(profile)
    return _hypothesis(hypothesis, bounds, profile)


def validate_plan(plan):
    """Validate the complete run request before any computation starts."""
    _keys(
        plan,
        "plan",
        ("schema_version", "profile", "snapshot", "hypothesis", "bounds", "metric", "budget"),
    )
    _schema(plan["schema_version"], "plan")
    profile = validate_profile(plan["profile"])
    snapshot = validate_snapshot(plan["snapshot"])
    bounds = validate_bounds(plan["bounds"])
    metric = validate_metric(plan["metric"])
    budget = validate_budget(plan["budget"])
    unknown = [
        name
        for name in bounds["detectors"]
        if name not in {detector["name"] for detector in profile["detectors"]}
    ]
    if unknown:
        raise ContractError(
            "bounds.detectors: детекторы отсутствуют в профиле: " + ", ".join(unknown)
        )
    hypothesis = _hypothesis(plan["hypothesis"], bounds, profile)
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "snapshot": snapshot,
        "hypothesis": hypothesis,
        "bounds": bounds,
        "metric": metric,
        "budget": budget,
    }


def plan_digest(plan):
    return digest(validate_plan(plan))


def _version_value(value, path):
    if isinstance(value, str):
        return _string(value, path)
    if isinstance(value, dict):
        result = _json_object(value, path)
        if not result:
            raise ContractError(f"{path}: пустое значение версии")
        return result
    if isinstance(value, (list, tuple)):
        result = _json_value(value, path)
        if not result:
            raise ContractError(f"{path}: пустое значение версии")
        return result
    raise ContractError(
        f"{path}: версия должна быть непустой строкой, объектом или списком"
    )


def validate_versions(versions):
    """Validate input versions used by the repeat key (models, rules, code, metric policy)."""
    _keys(versions, "versions", VERSION_FIELDS)
    return {
        name: _version_value(versions[name], f"versions.{name}")
        for name in VERSION_FIELDS
    }


def input_components(profile, snapshot, versions):
    """Normalise profile, snapshot and input versions into one content identity."""
    profile_hash = (
        _hex(profile, "profile") if isinstance(profile, str) else profile_digest(profile)
    )
    snapshot_hash = (
        _hex(snapshot, "snapshot")
        if isinstance(snapshot, str)
        else snapshot_digest(snapshot)
    )
    return {
        "profile": profile_hash,
        "snapshot": snapshot_hash,
        "versions": validate_versions(versions),
    }


def repeat_key(profile, snapshot, versions):
    """Content key of one candidate execution: profile, snapshot and input versions."""
    return digest(
        {
            "schema_version": SCHEMA_VERSION,
            **input_components(profile, snapshot, versions),
        }
    )


def validate_cache_summary(entry, mode):
    """Public worker projection, shared by HTTP and the in-process Dot adapter."""
    stages = {"wd_full", "wd_crop", "yolo_geometry", "sam_geometry"}
    counters = {"deferred_regions", "invalid_inputs", "missing_resources"}
    fields = counters | {"ready", "estimated_calls"}
    if (not isinstance(entry, dict) or set(entry) not in (fields, fields | {"schedule"})
            or entry.get("schedule", "staged_cpu") != "staged_cpu"
            or type(entry["ready"]) is not bool):
        raise ValueError("Invalid cache plan entry")
    calls = entry["estimated_calls"]
    if (not isinstance(calls, dict) or set(calls) != stages
            or any(type(n) is not int or n < 0 for n in
                   (*calls.values(), *(entry[k] for k in counters)))
            or (mode == "reuse_only" and any(calls.values()))
            or (entry["ready"] and (any(calls.values()) or any(entry[k] for k in counters)))):
        raise ValueError("Invalid cache plan counters")

