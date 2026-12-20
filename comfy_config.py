"""Portable pipeline presets: settings only, never model objects or image data."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .Scripts.configs import DetectorConfig
from .Scripts.sam_config import finite_number, positive_integer
from .Scripts.tag_utils import parse_tags, TagMatcher, REGEX_RULE_FIELDS
from .Scripts.tag_postprocessing import validate_chain


DEFAULT_SAM_MODEL = {"model": "unsloth/sam3.1", "device": "auto", "download_missing": True,
                     "local_model_path": ""}


def unique_names(names):
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Source names must be nonempty text")
    if len(set(names)) != len(names):
        raise ValueError("Source names must be unique across YOLO and SAM")
    if 'full' in names:
        raise ValueError("Source name 'full' is reserved for the full image")


def combine_detectors(groups):
    configs, models = [], {}
    for group in groups:
        rows, loaded = group
        configs.extend(rows)
        for path, model in loaded.items():
            models.setdefault(path, model)
    unique_names([config.name for config in configs])
    return configs, models


def combine_sources(groups):
    sources = [deepcopy(source) for group in groups for source in group]
    unique_names([source["name"] for source in sources])
    return sources


def validate_config(data):
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("WDV3 config requires schema_version=1")
    data = deepcopy(data)
    options = data.setdefault("options", {})
    allowed = {"general_threshold", "character_threshold", "image_batch_size", "region_batch_size",
               "replace_underscores", "escape_parentheses", "remove_tags", "prefix_tags", "suffix_tags",
               "remove_tags_regex", "tag_separator", "sam_batch_size",'cache_mode','cache_dataset_root','cache_refresh','low_memory_mode',
               'schedule','reserve_mib','tree_limit_mib','poll_seconds'}
    allowed.add('custom_rules')
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("Unknown tagging settings in config")
    for name, value in options.items():
        if name=='cache_mode' and value not in ('reuse','reuse_only','refresh','off'):
            raise ValueError('Invalid cache_mode')
        if name == 'schedule':
            from .Scripts.low_ram_mode import normalize_schedule
            normalize_schedule(value, options.get('low_memory_mode', True))
            continue
        if name == 'reserve_mib':
            from .Scripts.low_ram_mode import normalize_limits
            normalize_limits(reserve_mib=value)
            continue
        if name == 'tree_limit_mib':
            from .Scripts.low_ram_mode import normalize_limits
            normalize_limits(tree_limit_mib=value)
            continue
        if name == 'poll_seconds':
            from .Scripts.low_ram_mode import normalize_limits
            normalize_limits(poll_seconds=value)
            continue
        if name == 'custom_rules':
            from .Scripts.custom_rules import rules
            options[name] = rules(value)
        elif name == 'remove_tags_regex':
            if not isinstance(value, list):
                raise ValueError('remove_tags_regex must be a list of patterns')
            TagMatcher(patterns=value, field=name)
        elif name.endswith("threshold"):
            finite_number(value, name, maximum=1)
        elif name.endswith("batch_size"):
            positive_integer(value, name)
        elif name in ("replace_underscores", "escape_parentheses", "low_memory_mode"):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be boolean")
        elif not isinstance(value, str):
            raise ValueError(f"{name} must be text")
    detectors = data.setdefault("detectors", [])
    sources = data.setdefault("sam_sources", [])
    if not isinstance(detectors, list) or not isinstance(sources, list):
        raise ValueError("detectors and sam_sources must be arrays")
    names = []
    for row in detectors:
        config = DetectorConfig(**row)
        names.append(config.name)
        if not isinstance(config.model_path, str) or not config.model_path.strip():
            raise ValueError("YOLO model_path must be nonempty")
        finite_number(config.confidence, "YOLO confidence", maximum=1)
        if config.device not in ('auto','cpu','cuda') or not isinstance(config.download_missing, bool):
            raise ValueError('Invalid YOLO device or download_missing')
        classes = row.get("classes")
        if classes is not None and (not isinstance(classes, list) or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in classes)):
            raise ValueError("YOLO classes must be nonnegative integers or null")
        validate_rules(row)
    for source in sources:
        names.append(source["name"])
        if not isinstance(source["prompt"], str) or not source["prompt"].strip():
            raise ValueError("SAM prompt must be nonempty")
        for name in ("confidence", "mask_threshold"):
            finite_number(source[name], name, maximum=1)
        for name in ("min_mask_area_px", "max_regions"):
            positive_integer(source[name], name)
        padding = source["padding_px"]
        if isinstance(padding, bool) or not isinstance(padding, int) or padding < 0:
            raise ValueError("padding_px must be a nonnegative integer")
        if source["view_mode"] not in ("bbox", "mask"):
            raise ValueError("SAM view_mode must be bbox or mask")
        validate_rules(source.get("rules", {}))
    unique_names(names)
    model = data.get("sam_model")
    if model is None and sources:
        model = deepcopy(DEFAULT_SAM_MODEL)
    if model is not None:
        if not isinstance(model, dict) or set(model) - DEFAULT_SAM_MODEL.keys():
            raise ValueError("Invalid SAM model settings")
        model = {**DEFAULT_SAM_MODEL, **model}
        if model["model"] != "unsloth/sam3.1" or model["device"] not in ("auto", "cpu", "cuda"):
            raise ValueError("Unsupported SAM model or device")
        if not isinstance(model["download_missing"], bool) or not isinstance(model["local_model_path"], str):
            raise ValueError("Invalid SAM download setting or local path")
    data["sam_model"] = model
    if 'postprocessing' in data:
        data['postprocessing'] = validate_chain(data['postprocessing'])
    if data.get('save_settings') is not None:
        from .Scripts.result_files import save_settings
        data['save_settings'] = save_settings(data['save_settings'])
    if 'calculation_store' in data and data['calculation_store'] is not None:
        store=data['calculation_store']
        if not isinstance(store,dict) or not isinstance(store.get('dataset_root'),str) or store.get('mode','reuse') not in ('reuse','reuse_only','refresh'):
            raise ValueError('Invalid calculation_store settings')
    if 'inference' in data and data['inference'] is not None:
        from .comfy_persistent_runtime import normalize_inference
        data['inference']=normalize_inference(data['inference'])
    if 'caption_read' in data and data['caption_read'] is not None:
        from .Scripts.caption_files import parse_caption
        parse_caption('',**data['caption_read'])
    if 'caption_edit' in data and data['caption_edit'] is not None:
        from .Scripts.caption_files import edit_caption,document_from_tags
        edit_caption(document_from_tags([]),data['caption_edit'])
    if 'caption_export' in data and data['caption_export'] is not None:
        from .Scripts.caption_files import export_config
        data['caption_export']=export_config(**data['caption_export'])
    if 'ensemble' in data:
        from .comfy_ensemble import from_config
        from_config(data['ensemble'])
    return data


def validate_rules(rules):
    if not isinstance(rules, dict):
        raise ValueError("Region rules must be an object")
    if 'custom_rules' in rules:
        from .Scripts.custom_rules import rules as validate_custom
        rules['custom_rules'] = validate_custom(rules['custom_rules'])
    if 'wd_view' in rules:
        from .Scripts.sam_config import wd_config
        wd_config(rules['wd_view'])
    if rules.get('children') is not None:
        from .comfy_nested import validate_children
        validate_children(rules['children'])
    for field in REGEX_RULE_FIELDS:
        name = field + '_regex'
        value = rules.get(name, [])
        if value is not None and not isinstance(value, list):
            raise ValueError(f'{name} must be a list of patterns')
        TagMatcher(patterns=value, field=name, source=rules.get('name'))
    for name in ("region_gen_threshold", "region_char_threshold"):
        if rules.get(name) is not None:
            finite_number(rules[name], name, maximum=1)
    for name in ("remove_tags_from_full", "remove_tags_from_region", "exclude_from_region", "only_from_source", "allowed_tags", "full_image_only_tags"):
        value = rules.get(name)
        if value is not None and (not isinstance(value, list) or any(not isinstance(tag, str) for tag in value)):
            raise ValueError(f"{name} must be a list of tags")
        if name in ("only_from_source", "allowed_tags"):
            rules[name] = parse_tags(value)
    for name, value in (rules.get("add_tags_to_region") or {}).items():
        if not isinstance(name, str):
            raise ValueError("Tag name must be text")
        finite_number(value, "Assigned tag score", maximum=1)


def config_data(options=None, detectors=None, sources=None, sam_model=None, postprocessing=None, **dataset_settings):
    configs = detectors[0] if detectors is not None else []
    data = {"schema_version": 1, "options": dict(options or {}),
                            "detectors": [config.to_dict() for config in configs],
                            "sam_sources": sources or [],
                            "sam_model": sam_model.get("loader_options") if sam_model is not None else None}
    if postprocessing is not None:
        data['postprocessing'] = postprocessing
    if set(dataset_settings)-{'calculation_store','inference','caption_read','caption_edit','caption_export','save_settings','ensemble'}:
        raise ValueError('Unknown dataset settings')
    data.update({k:v for k,v in dataset_settings.items() if v is not None})
    return validate_config(data)


def config_values(data):
    data = validate_config(data)
    configs = []
    for row in data["detectors"]:
        config = DetectorConfig(**row)
        config.classes = row.get("classes")
        configs.append(config)
    return data["options"], (configs, {}), data["sam_sources"], data["sam_model"]


def save_config(directory, name, data, overwrite=False):
    name = name.strip()
    if not name or len(name) > 80 or not name[0].isalnum() or any(
        not (c.isalnum() or c in " _-") for c in name):
        raise ValueError("Preset name: letters, digits, spaces, _ and - only")
    if name.upper() in {"CON", "PRN", "AUX", "NUL", *[f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)]}:
        raise ValueError("This preset name is reserved on Windows")
    data = validate_config(data)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".json")
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return path
