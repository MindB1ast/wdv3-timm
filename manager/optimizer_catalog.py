"""Read-only catalog of WDV3 example graphs, model cards and diagnostics.

The optimizer uses this module to inspect the five versioned ComfyUI examples
named in ``openspec/changes/add-wdv3-optimizer/design.md``, search them by
goal, report model readiness on complete/incomplete installs and block
incompatible snapshots with explicit diagnostics.

Constraints:
- standard library only; no ComfyUI, torch, network or model-weight imports;
- files under ``examples/`` are only read, never modified;
- unknown nodes, unsupported layout/version and missing models are reported,
  never silently replaced;
- this module never downloads or installs models.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "examples"
CHECKED_AT = "2026-12-18"
SUPPORTED_WORKFLOW_VERSIONS = (0.4,)

# ---------------------------------------------------------------------------
# Node schemas used by the five example graphs.
#
# Widgets are listed in ComfyUI serialization order. Typed inputs are listed
# in link-slot order (widget sockets are not link slots in UI workflows).
# ``widget_lengths`` allows optional widgets to be absent in older layouts.
# ---------------------------------------------------------------------------

_OPTION_WIDGETS = [
    "general_threshold", "character_threshold", "image_batch_size",
    "region_batch_size", "replace_underscores", "escape_parentheses",
    "remove_tags", "prefix_tags", "suffix_tags", "remove_tags_regex",
    "tag_separator", "sam_batch_size", "cache_mode", "cache_dataset_root",
    "cache_refresh", "low_memory_mode",
]
_REGION_RULE_WIDGETS = [
    "general_threshold", "character_threshold", "remove_from_full",
    "remove_from_regions", "add_to_regions", "require_full_confirmation",
    "only_from_source", "allowed_tags", "full_image_only_tags",
    "remove_tags_from_full_regex", "remove_tags_from_region_regex",
    "exclude_from_region_regex", "only_from_source_regex",
    "allowed_tags_regex", "full_image_only_tags_regex",
    "child_tag_route", "tag_enabled", "wd_view_enabled", "padding_unit",
    "padding_value", "background_color",
]
_CUSTOM_RULE_WIDGETS = [
    "rule_id", "enabled", "phase", "anchors", "anchor_sources", "depth",
    "source", "source_names", "reading_set", "target", "target_names",
    "category", "mode", "literal", "tag_regex", "action", "score",
    "score_policy",
]
_NODE_SCHEMAS = {
    "LoadImage": {
        "title": "Load Image (ComfyUI)",
        "widgets": ["image", "upload"],
        "widget_lengths": [1, 2],
        "inputs": [],
        "outputs": [("IMAGE", "IMAGE"), ("MASK", "MASK")],
    },
    "WDV3ModelLoader": {
        "title": "WDV3 Load Tagger Model",
        "widgets": ["model", "device", "download_missing",
                    "local_model_path", "repo_id"],
        "widget_lengths": [5],
        "inputs": [],
        "outputs": [("wd_model", "WDV3_MODEL"), ("model_info", "STRING")],
    },
    "WDV3Options": {
        "title": "WDV3 Tagging Settings",
        "widgets": _OPTION_WIDGETS,
        "widget_lengths": [16],
        "inputs": [],
        "outputs": [("options", "WDV3_OPTIONS")],
    },
    "WDV3RegionRules": {
        "title": "WDV3 Region Tag Rules",
        "widgets": _REGION_RULE_WIDGETS,
        "widget_lengths": [17, 21],
        "inputs": [
            ("child_detectors", "WDV3_DETECTORS"),
            ("child_sam_model", "WDV3_SAM_MODEL"),
            ("child_sources", "WDV3_SAM_SOURCES"),
            ("local_operations", "WDV3_POSTPROCESSING"),
            ("aggregate_operations", "WDV3_POSTPROCESSING"),
            ("custom_rules", "WDV3_TAG_RULES"),
        ],
        "outputs": [("rules", "WDV3_RULES")],
    },
    "WDV3YOLODetector": {
        "title": "WDV3 YOLO Detector",
        "widgets": ["model", "source_name", "confidence", "classes",
                    "custom_model_path", "device", "download_missing"],
        "widget_lengths": [7],
        "inputs": [("rules", "WDV3_RULES"),
                   ("previous_detectors", "WDV3_DETECTORS")],
        "outputs": [("detectors", "WDV3_DETECTORS")],
    },
    "WDV3SAMLoader": {
        "title": "WDV3 Load SAM 3.1",
        "widgets": ["model", "device", "download_missing",
                    "local_model_path"],
        "widget_lengths": [4],
        "inputs": [],
        "outputs": [("sam_model", "WDV3_SAM_MODEL")],
    },
    "WDV3SAMSource": {
        "title": "WDV3 SAM Text / Region Settings",
        "widgets": ["source_name", "prompt", "confidence", "mask_threshold",
                    "min_mask_area_px", "max_regions", "view_mode",
                    "padding_px"],
        "widget_lengths": [8],
        "inputs": [("rules", "WDV3_RULES"),
                   ("previous_sources", "WDV3_SAM_SOURCES")],
        "outputs": [("sources", "WDV3_SAM_SOURCES")],
    },
    "WDV3CombineDetectors": {
        "title": "WDV3 Combine YOLO Detectors",
        "widgets": [],
        "widget_lengths": [0],
        "dynamic_inputs": ("detectors.detector", "WDV3_DETECTORS"),
        "inputs": [],
        "outputs": [("detectors", "WDV3_DETECTORS")],
    },
    "WDV3CombineSAMSources": {
        "title": "WDV3 Combine SAM Queries",
        "widgets": [],
        "widget_lengths": [0],
        "dynamic_inputs": ("sources.source", "WDV3_SAM_SOURCES"),
        "inputs": [],
        "outputs": [("sources", "WDV3_SAM_SOURCES")],
    },
    "WDV3Tagger": {
        "title": "WDV3 Tag Image / Regions",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [
            ("images", "IMAGE"), ("wd_model", "WDV3_MODEL"),
            ("detectors", "WDV3_DETECTORS"),
            ("sam_regions", "WDV3_SAM_REGIONS"),
            ("options", "WDV3_OPTIONS"), ("sam_model", "WDV3_SAM_MODEL"),
            ("sources", "WDV3_SAM_SOURCES"),
        ],
        "outputs": [
            ("tags", "STRING"), ("results_json", "STRING"),
            ("sam_regions", "WDV3_SAM_REGIONS"),
            ("result_package", "WDV3_RESULT_PACKAGE"),
        ],
    },
    "WDV3Preview": {
        "title": "WDV3 Results Viewer",
        "widgets": ["preview_limit"],
        "widget_lengths": [1],
        "inputs": [("results_json", "STRING"), ("images", "IMAGE"),
                   ("sam_regions", "WDV3_SAM_REGIONS")],
        "outputs": [],
    },
    "WDV3CollectEvidence": {
        "title": "WDV3 Collect Evidence",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [
            ("images", "IMAGE"), ("wd_model", "WDV3_MODEL"),
            ("options", "WDV3_OPTIONS"), ("detectors", "WDV3_DETECTORS"),
            ("sam_model", "WDV3_SAM_MODEL"),
            ("sources", "WDV3_SAM_SOURCES"),
        ],
        "outputs": [("evidence", "WDV3_EVIDENCE"),
                    ("regions", "WDV3_REGIONS")],
    },
    "WDV3ApplyFilters": {
        "title": "WDV3 Apply Filters",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [("evidence", "WDV3_EVIDENCE"), ("options", "WDV3_OPTIONS"),
                   ("detectors", "WDV3_DETECTORS"),
                   ("sources", "WDV3_SAM_SOURCES")],
        "outputs": [("results", "WDV3_RESULTS"), ("tags", "STRING"),
                    ("results_json", "STRING")],
    },
    "WDV3FilterTagSets": {
        "title": "WDV3 Filter Tag Sets",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [("evidence", "WDV3_EVIDENCE"), ("options", "WDV3_OPTIONS"),
                   ("detectors", "WDV3_DETECTORS"),
                   ("sources", "WDV3_SAM_SOURCES"),
                   ("postprocessing", "WDV3_POSTPROCESSING")],
        "outputs": [("tag_sets", "WDV3_TAG_SETS")],
    },
    "WDV3MergeTagSets": {
        "title": "WDV3 Merge Tag Sets",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [("tag_sets", "WDV3_TAG_SETS")],
        "outputs": [("results", "WDV3_RESULTS"), ("tags", "STRING"),
                    ("results_json", "STRING")],
    },
    "WDV3Inspect": {
        "title": "WDV3 Inspect",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [("results", "WDV3_RESULTS"),
                   ("evidence", "WDV3_EVIDENCE"),
                   ("regions", "WDV3_REGIONS"),
                   ("tag_sets", "WDV3_TAG_SETS")],
        "outputs": [("report", "WDV3_REPORT"), ("images", "IMAGE"),
                    ("tags", "STRING")],
    },
    "WDV3ExportReport": {
        "title": "WDV3 Export Report",
        "widgets": ["output_directory", "prefix", "save_json", "save_html",
                    "save_txt"],
        "widget_lengths": [5],
        "inputs": [("report", "WDV3_REPORT"), ("results", "WDV3_RESULTS")],
        "outputs": [("json_path", "STRING"), ("html_path", "STRING"),
                    ("txt_path", "STRING")],
    },
    "WDV3CustomTagRule": {
        "title": "WDV3 Custom Tag Rule",
        "widgets": _CUSTOM_RULE_WIDGETS,
        "widget_lengths": [18],
        "inputs": [("previous_rules", "WDV3_TAG_RULES"),
                   ("condition", "WDV3_TAG_CONDITION")],
        "outputs": [("custom_rules", "WDV3_TAG_RULES"),
                    ("postprocessing", "WDV3_POSTPROCESSING")],
    },
    "WDV3TagRuleExample": {
        "title": "WDV3 Tag Rule Example",
        "widgets": [],
        "widget_lengths": [0],
        "inputs": [("rules", "WDV3_RULES")],
        "outputs": [("evidence", "WDV3_EVIDENCE")],
    },
    "WDV3SaveConfig": {
        "title": "WDV3 Save Pipeline Config",
        "widgets": ["preset_name", "overwrite"],
        "widget_lengths": [2],
        "inputs": [
            ("options", "WDV3_OPTIONS"), ("detectors", "WDV3_DETECTORS"),
            ("sources", "WDV3_SAM_SOURCES"),
            ("sam_model", "WDV3_SAM_MODEL"),
            ("postprocessing", "WDV3_POSTPROCESSING"),
            ("calculation_store", "WDV3_CALCULATION_STORE"),
            ("inference", "WDV3_INFERENCE"),
            ("caption_read", "WDV3_CAPTION_READ"),
            ("caption_edit", "WDV3_CAPTION_EDIT"),
            ("caption_export", "WDV3_CAPTION_EXPORT"),
            ("save_settings", "WDV3_RESULT_SAVE_SETTINGS"),
            ("wd_model", "WDV3_MODEL"),
        ],
        "outputs": [("config_path", "STRING")],
    },
    "WDV3LoadConfig": {
        "title": "WDV3 Load Pipeline Config",
        "widgets": ["preset"],
        "widget_lengths": [1],
        "inputs": [],
        "outputs": [
            ("options", "WDV3_OPTIONS"), ("detectors", "WDV3_DETECTORS"),
            ("sources", "WDV3_SAM_SOURCES"),
            ("sam_model", "WDV3_SAM_MODEL"),
            ("postprocessing", "WDV3_POSTPROCESSING"),
            ("calculation_store", "WDV3_CALCULATION_STORE"),
            ("inference", "WDV3_INFERENCE"),
            ("caption_read", "WDV3_CAPTION_READ"),
            ("caption_edit", "WDV3_CAPTION_EDIT"),
            ("caption_export", "WDV3_CAPTION_EXPORT"),
            ("save_settings", "WDV3_RESULT_SAVE_SETTINGS"),
            ("wd_model", "WDV3_MODEL"),
            ("coordinate_profiles", "WDV3_COORDINATE_PROFILES"),
        ],
    },
}

# ---------------------------------------------------------------------------
# Versioned example-graph metadata. Hashes are pinned; a changed original is
# reported as example_hash_mismatch instead of being silently accepted.
# ---------------------------------------------------------------------------

_EXAMPLE_DEFINITIONS = {
    "pipeline_yolo": {
        "file": "comfyui_wdv3_pipeline_yolo.json",
        "sha256": "11bdb6751ee320fba2e01ae0ea628c1950ff7b068a1cb61aa1a1c60118f66adc",
        "title": "Tag Image / Regions + один YOLO Detector",
        "purpose": (
            "Базовый одиночный проход: WD тегирует полный кадр и один "
            "YOLO-источник person (bbox-вырезки), затем объединяет теги в caption. "
            "Подходит как отправная точка для замены YOLO-весов/классов, включая "
            "поиск аксессуаров вроде bow/ribbon при наличии совместимых .pt."
        ),
        "search_terms": [
            "pipeline", "yolo", "single yolo", "one detector", "person",
            "regions", "bbox", "crop", "full frame", "tagging", "basic",
            "preview", "accessories", "bow", "ribbon", "украшения", "банты",
            "ленты", "вырезка", "регионы", "детектор",
        ],
        "branches": [
            {"name": "full_frame", "nodes": [1, 2, 3, 4],
             "description": "LoadImage → WDV3Tagger: images, wd_model, options; полный кадр тегируется WD без региональных источников."},
            {"name": "yolo_person", "nodes": [6, 7],
             "description": "WDV3RegionRules(6) → WDV3YOLODetector(7, model=person_yolov8m-seg.pt, source_name=person, confidence=0.35, classes='0') → WDV3Tagger.detectors: один YOLO-источник person, прямоугольные вырезки bbox тегируются WD."},
            {"name": "preview", "nodes": [4, 5],
             "description": "WDV3Tagger.results_json → WDV3Preview(preview_limit=16) вместе с images из LoadImage: просмотр тегов, областей и оценок без сохранения файлов."},
        ],
        "editable": [
            {"node_type": "WDV3YOLODetector", "node_id": 7,
             "fields": ["model", "source_name", "confidence", "classes", "custom_model_path", "device", "download_missing"],
             "note": "Замена модели/классов/порога детекции; для bow/ribbon нужны совместимые веса и корректные числовые class ids."},
            {"node_type": "WDV3RegionRules", "node_id": 6,
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags", "child_tag_route", "tag_enabled"],
             "note": "Пороги WD и правила тегов только для региона person; full_image_only_tags закрепляет композиционные теги за полным кадром."},
            {"node_type": "WDV3Options", "node_id": 3,
             "fields": ["general_threshold", "character_threshold", "replace_underscores", "escape_parentheses", "remove_tags", "prefix_tags", "suffix_tags", "tag_separator", "cache_mode", "low_memory_mode"],
             "note": "Глобальные пороги и формат caption; в примере cache_mode=reuse."},
            {"node_type": "WDV3Preview", "node_id": 5, "fields": ["preview_limit"],
             "note": "Меняет только показ результатов, не inference."},
        ],
        "constraints": [
            "Нужны WD (vit) и точные веса YOLO person_yolov8m-seg.pt. Установку можно проверить, передав корень ComfyUI вместе с корнем проекта.",
            "YOLO-суффикс -seg не меняет вырезку: WDV3YOLODetector использует bbox, а не маску.",
            "Один и тот же IMAGE передаётся в Tagger и Preview; preview_limit не влияет на результат.",
            "classes — числовые ID классов YOLO; '0' для COCO person, не текстовая подсказка.",
        ],
        "dependencies": [
            "WD tagger (SmilingWolf/wd-vit-tagger-v3, alias vit) или иной совместимый WD.",
            "YOLO .pt с классом person (Bingsu/adetailer: person_yolov8m-seg.pt).",
            "ComfyUI core LoadImage.",
        ],
        "result_parsing": {
            "outputs": {
                "tags": "STRING-список: одна строка caption на изображение.",
                "results_json": "STRING-список: JSON-документ на изображение.",
                "results": "WDV3_RESULTS (внутренний Bundle) для Merge Results/Merge Tag Sets.",
            },
            "example": (
                "import json; detail = json.loads(results_json[0]); "
                "detail['image_path']; detail['full_image']['general']; "
                "detail['detectors']['person'][0]['bbox']; "
                "detail['decisions']"
            ),
            "fields": ["image_path/image_id", "full_image (general, character, ratings, decisions)",
                       "detectors{source: [region records with bbox, region_id]}",
                       "merged_tags", "decisions", "settings"],
            "preview": "WDV3Preview показывает results_json и (при подключении) images; оригиналы не изменяются.",
        },
    },
    "multi_yolo": {
        "file": "comfyui_wdv3_multi_yolo.json",
        "sha256": "70cdd5430d15b76b7b7d00cc9136c0714fcb882d7234ac8190c09b675d97abb9",
        "title": "Tag Image / Regions + несколько YOLO Detector",
        "purpose": (
            "Два независимых YOLO-источника (person и face) с разными настройками "
            "правил объединяются в один detectors через Combine YOLO Detectors; "
            "полный кадр и оба региональных потока тегируются WD в одном проходе. "
            "Показывает ветвление и отдельные пороги/правила для источников."
        ),
        "search_terms": [
            "multi yolo", "multiple yolo", "combine detectors", "person", "face",
            "branches", "regions", "bbox", "crop", "tagging", "preview",
            "accessories", "bow", "ribbon", "украшения", "банты", "ленты",
            "несколько детекторов", "ветки", "вырезка",
        ],
        "branches": [
            {"name": "full_frame", "nodes": [1, 2, 3, 4],
             "description": "LoadImage → WDV3Tagger: полный кадр WD + общие options."},
            {"name": "yolo_person", "nodes": [11, 12],
             "description": "WDV3RegionRules(11, пороги 0.35/0.75) → WDV3YOLODetector(12, person_yolov8m-seg.pt, source_name=person, confidence=0.35, classes='0') → CombineDetectors(10) вход detectors.detector0."},
            {"name": "yolo_face", "nodes": [13, 14],
             "description": "WDV3RegionRules(13, пороги 0.25/0.85) → WDV3YOLODetector(14, face_yolov9c.pt, source_name=face, confidence=0.30, classes='0') → CombineDetectors(10) вход detectors.detector1."},
            {"name": "combine", "nodes": [10, 4],
             "description": "WDV3CombineDetectors(10) объединяет оба стека в один detectors → WDV3Tagger.detectors; имена источников person и face должны оставаться уникальными."},
            {"name": "preview", "nodes": [4, 5],
             "description": "WDV3Tagger.results_json → WDV3Preview; результат содержит regions для person и face отдельно."},
        ],
        "editable": [
            {"node_type": "WDV3YOLODetector", "node_id": 12,
             "fields": ["model", "source_name", "confidence", "classes", "custom_model_path", "device", "download_missing"],
             "note": "Ветка person: можно заменить модель/классы/порог; для bow/ribbon потребуются подходящие веса."},
            {"node_type": "WDV3YOLODetector", "node_id": 14,
             "fields": ["model", "source_name", "confidence", "classes", "custom_model_path", "device", "download_missing"],
             "note": "Ветка face: отдельная модель face_yolov9c.pt и свой confidence."},
            {"node_type": "WDV3RegionRules", "node_id": 11,
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags", "child_tag_route", "tag_enabled"],
             "note": "Правила только для person (0.35/0.75)."},
            {"node_type": "WDV3RegionRules", "node_id": 13,
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags", "child_tag_route", "tag_enabled"],
             "note": "Правила только для face (0.25/0.85); можно менять независимо от person."},
            {"node_type": "WDV3Options", "node_id": 3,
             "fields": ["general_threshold", "character_threshold", "tag_separator", "cache_mode", "low_memory_mode"],
             "note": "Общие пороги и формат; не переопределяют региональные пороги источников."},
        ],
        "constraints": [
            "Нужны обе YOLO-модели: face_yolov9c.pt и person_yolov8m-seg.pt. Версия person_yolov8s-seg.pt не заменяет person_yolov8m-seg.pt.",
            "source_name должны быть уникальны среди YOLO и SAM источников в одном графе.",
            "Правила RegionRules применяются к своему источнику; общие full_image_only_tags действуют глобально на регионы.",
            "Комбинируются только detectors; Combine YOLO Detectors не поддерживает произвольные операции.",
        ],
        "dependencies": [
            "WD tagger alias vit.",
            "YOLO Bingsu/adetailer: person_yolov8m-seg.pt и face_yolov9c.pt.",
            "ComfyUI core LoadImage.",
        ],
        "result_parsing": {
            "outputs": {
                "tags": "STRING-список caption на изображение.",
                "results_json": "STRING-список JSON на изображение с отдельными ключами detectors['person'] и detectors['face'].",
            },
            "example": (
                "import json; detail = json.loads(results_json[0]); "
                "sorted(detail['detectors']); "
                "[r['region_id'] for r in detail['detectors']['face']]"
            ),
            "fields": ["full_image", "detectors{person, face}", "merged_tags",
                       "decisions", "settings/declared_sources"],
            "preview": "WDV3Preview показывает results_json и images; регионы разных источников различимы по имени.",
        },
    },
    "multi_sam": {
        "file": "comfyui_wdv3_multi_sam.json",
        "sha256": "2c1d42cc8091a86f7e10af061ad5c4bbf973024e1ef4e36e29599675dacb0585",
        "title": "Tag Image / Regions + SAM 3.1 с несколькими текстовыми запросами",
        "purpose": (
            "Три SAM-запроса (person_detail, person_context, cup) с разными "
            "prompt, confidence, view_mode/padding_px и правилами объединяются "
            "через Combine SAM Queries; SAM находит маски по тексту, WD тегирует "
            "вырезки. Показывает изменение геометрии вырезки (mask/bbox, padding)."
        ),
        "search_terms": [
            "multi sam", "sam", "sam3", "sam 3.1", "text prompt", "prompt",
            "open vocabulary", "segmentation", "mask", "bbox", "padding",
            "person", "cup", "combine queries", "accessories", "bow", "ribbon",
            "украшения", "банты", "ленты", "маска", "запрос", "вырезка",
        ],
        "branches": [
            {"name": "full_frame", "nodes": [1, 2, 3, 4],
             "description": "LoadImage → WDV3Tagger: полный кадр WD + options (cache_mode=reuse)."},
            {"name": "sam_model", "nodes": [8, 4],
             "description": "WDV3SAMLoader(8, model=unsloth/sam3.1, device=auto, download_missing=True, local_model_path='') → WDV3Tagger.sam_model; локальная папка models/sam3 используется автоматически при наличии model.safetensors."},
            {"name": "sam_person_detail", "nodes": [11, 12],
             "description": "WDV3RegionRules(11, 0.30/0.85) → WDV3SAMSource(12, source_name=person_detail, prompt=person, confidence=0.60, mask_threshold=0.5, min_mask_area_px=32, max_regions=16, view_mode=mask, padding_px=0) → CombineSAM(10)."},
            {"name": "sam_person_context", "nodes": [13, 14],
             "description": "WDV3RegionRules(13, 0.40/0.65) → WDV3SAMSource(14, source_name=person_context, prompt=person, confidence=0.35, view_mode=bbox, padding_px=32) → CombineSAM(10): та же подсказка person, другой режим вырезки и отступ."},
            {"name": "sam_cup", "nodes": [15, 16],
             "description": "WDV3RegionRules(15, 0.30/0.75) → WDV3SAMSource(16, source_name=cup, prompt=cup, confidence=0.45, view_mode=mask, padding_px=8) → CombineSAM(10): отдельный объект со своим prompt."},
            {"name": "combine_and_preview", "nodes": [10, 4, 5],
             "description": "WDV3CombineSAMSources(10) → WDV3Tagger.sources; Tagger.results_json и sam_regions → WDV3Preview. Для bow/ribbon можно заменить prompt у SAMSource и сравнить mask/bbox и padding."},
        ],
        "editable": [
            {"node_type": "WDV3SAMSource", "node_ids": [12, 14, 16],
             "fields": ["source_name", "prompt", "confidence", "mask_threshold", "min_mask_area_px", "max_regions", "view_mode", "padding_px"],
             "note": "Главные поля для смены объекта/вырезки: prompt='bow' или 'ribbon', view_mode 'mask'↔'bbox', padding_px, пороги; точность SAM для аксессуаров не гарантируется."},
            {"node_type": "WDV3RegionRules", "node_ids": [11, 13, 15],
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags", "child_tag_route", "tag_enabled"],
             "note": "Пороги и правила тегов для каждого SAM-источника отдельно."},
            {"node_type": "WDV3SAMLoader", "node_id": 8,
             "fields": ["model", "device", "download_missing", "local_model_path"],
             "note": "Модель SAM 3.1, устройство и локальный путь; локальный checkpoint 1.68 GB BF16."},
            {"node_type": "WDV3Options", "node_id": 3,
             "fields": ["general_threshold", "character_threshold", "tag_separator", "cache_mode", "low_memory_mode"],
             "note": "Общие параметры WD и кэша."},
        ],
        "constraints": [
            "SAM требует одновременно sam_model и непустой список sources; имена источников уникальны.",
            "prompt — короткий текстовый запрос для сегментации, а не итоговый тег; сам факт маски не подтверждает тег.",
            "view_mode=mask заливает фон белым, bbox сохраняет исходный фон внутри прямоугольника; padding_px влияет на вырезку и может менять теги WD.",
            "Нужны локальные файлы SAM 3.1 (config, processor, tokenizer, веса) или разрешённая загрузка; на CPU сегментация медленная.",
            "SAM 3.1 не специализирован на аниме-аксессуарах; для bow/ribbon это открытый словарь с неизвестной точностью до замера.",
        ],
        "dependencies": [
            "WD tagger alias vit.",
            "SAM 3.1: unsloth/sam3.1 (models/sam3 или ComfyUI models/sam3/unsloth-sam3.1).",
            "ComfyUI core LoadImage.",
        ],
        "result_parsing": {
            "outputs": {
                "tags": "STRING-список caption на изображение.",
                "results_json": "STRING-список JSON с регионами SAM и тегами WD.",
                "sam_regions": "WDV3_SAM_REGIONS: маски и геометрия для Preview.",
            },
            "example": (
                "import json; detail = json.loads(results_json[0]); "
                "[(name, len(rows)) for name, rows in detail['detectors'].items()]; "
                "detail['detectors']['person_detail'][0]['bbox']"
            ),
            "fields": ["full_image", "detectors{person_detail, person_context, cup}",
                       "region records with bbox/view_mode/padding", "decisions", "settings"],
            "preview": "WDV3Preview получает results_json, images и sam_regions; видны прямоугольники и маски.",
        },
    },
    "evidence": {
        "file": "comfyui_wdv3_evidence.json",
        "sha256": "5b179c8d5b1c8d7ae09542add998d83f6df17ebf25605ea5acd715cf898f02ae",
        "title": "Collect Evidence → Apply Filters → Inspect → Export Report",
        "purpose": (
            "Двухэтапный граф без потери сырых оценок: Collect Evidence один раз "
            "сохраняет WD-оценки полного кадра и регионов (person и face), затем "
            "Apply Filters применяет пороги/правила без повторного inference. "
            "Inspect показывает выбранную стадию, Export Report сохраняет JSON, "
            "HTML и TXT. Показывает цепочку previous_detectors и региональное "
            "добавление тегов/ограничения для face."
        ),
        "search_terms": [
            "evidence", "collect evidence", "apply filters", "filters", "threshold",
            "rules", "inspect", "export report", "report", "html", "json", "txt",
            "refilter", "without inference", "person", "face", "add_to_regions",
            "require_full_confirmation", "accessories", "bow", "ribbon",
            "украшения", "банты", "ленты", "отчёт", "фильтры", "порог",
        ],
        "branches": [
            {"name": "full_frame", "nodes": [1, 2, 3],
             "description": "LoadImage + WDV3ModelLoader(vit) + WDV3Options → CollectEvidence(20): полный кадр и сырые оценки."},
            {"name": "yolo_person", "nodes": [6, 7],
             "description": "WDV3RegionRules(6, 0.35/0.75) → WDV3YOLODetector(7, person_yolov8m-seg.pt, source_name=person, confidence=0.35, classes='0')."},
            {"name": "yolo_face_chain", "nodes": [24, 25],
             "description": "WDV3RegionRules(24: 0.35/0.75, add_to_regions='face', require_full_confirmation='portrait, upper_body') → WDV3YOLODetector(25, face_yolov9c.pt, source_name=face, confidence=0.35, classes='0', previous_detectors ← detector(7)). Итоговый стек person+face подаётся в CollectEvidence и ApplyFilters."},
            {"name": "collect_evidence", "nodes": [20],
             "description": "WDV3CollectEvidence(20): images, wd_model, options, detectors(person+face) → evidence (сырые оценки) и regions (геометрия без оценок)."},
            {"name": "apply_filters", "nodes": [21],
             "description": "WDV3ApplyFilters(21): evidence + options + detectors(person+face) → results, tags, results_json; пороги и правила можно менять без повторного inference, если геометрия и имена источников совпадают."},
            {"name": "inspect_export", "nodes": [22, 23],
             "description": "WDV3Inspect(22): results → report, images, tags; WDV3ExportReport(23): output_directory='output/wdv3', prefix='report', save_json=true, save_html=true, save_txt=true → пути json_path/html_path/txt_path."},
        ],
        "editable": [
            {"node_type": "WDV3Options", "node_id": 3,
             "fields": ["general_threshold", "character_threshold", "remove_tags", "tag_separator", "cache_mode", "low_memory_mode"],
             "note": "Глобальные пороги/формат; изменение порогов и правил в ApplyFilters не требует нового CollectEvidence."},
            {"node_type": "WDV3RegionRules", "node_id": 24,
             "fields": ["general_threshold", "character_threshold", "add_to_regions", "require_full_confirmation", "remove_from_regions", "only_from_source", "allowed_tags", "full_image_only_tags"],
             "note": "Правила face: добавляет тег face к регионам и требует подтверждения portrait/upper_body полным кадром; можно менять без пересчёта, если не менять модель/confidence/геометрию."},
            {"node_type": "WDV3RegionRules", "node_id": 6,
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags"],
             "note": "Правила person."},
            {"node_type": "WDV3YOLODetector", "node_ids": [7, 25],
             "fields": ["model", "source_name", "confidence", "classes", "device", "download_missing"],
             "note": "Смена модели/classes/confidence требует нового CollectEvidence; одни и те же имена источников должны быть подключены к ApplyFilters."},
            {"node_type": "WDV3ExportReport", "node_id": 23,
             "fields": ["output_directory", "prefix", "save_json", "save_html", "save_txt"],
             "note": "Куда и в каком формате сохранять отчёт; каждый экспорт получает отдельную папку."},
        ],
        "constraints": [
            "Collect Evidence требует точные веса person_yolov8m-seg.pt и face_yolov9c.pt.",
            "Apply Filters может переиспользовать evidence только с тем же набором имён источников; менять модель/confidence/геометрию детекции без CollectEvidence нельзя.",
            "Inspect принимает ровно один вход стадии (results, evidence, regions или tag_sets).",
            "ExportReport пишет новые файлы отчёта и не изменяет исходные изображения и граф.",
        ],
        "dependencies": [
            "WD tagger alias vit.",
            "YOLO Bingsu/adetailer: person_yolov8m-seg.pt и face_yolov9c.pt.",
            "ComfyUI core LoadImage.",
        ],
        "result_parsing": {
            "outputs": {
                "evidence": "WDV3_EVIDENCE: сырые оценки WD (frames[].full_image.raw_scores и регионы) до порогов.",
                "results/tags/results_json": "Итог ApplyFilters: results Bundle, caption-строки и JSON-документы на изображение.",
                "report/json_path/html_path/txt_path": "Inspect.report и пути сохранённых Export Report файлов; пустая строка, если формат выключен.",
            },
            "example": (
                "import json; detail = json.loads(results_json[0]); "
                "detail['full_image']; detail['detectors']['face']; "
                "json_path, html_path, txt_path"
            ),
            "fields": ["full_image", "detectors{person, face}", "regions",
                       "decisions", "report/preview rows", "export paths"],
            "preview": "Inspect показывает выбранную стадию; ExportReport сохраняет HTML/JSON/TXT в отдельной папке.",
        },
    },
    "tag_rule_preset": {
        "file": "comfyui_wdv3_tag_rule_preset.json",
        "sha256": "077a58933fb85ebfcbe5e3f652bffdbe1850e85ac32553ce6089d2c6c2c71cdf",
        "title": "Custom Tag Rule + Load/Save Pipeline Config на фиксированных оценках",
        "purpose": (
            "Моделе-независимый пример: Custom Tag Rule face-copy копирует теги "
            ".*_eyes от региона face к родителю в фазе aggregate; RegionRules "
            "подключает цепочку к фиксированным оценкам Tag Rule Example, а "
            "Load Pipeline Config подключает postprocessing к Filter Tag Sets → "
            "Merge Tag Sets → Inspect. Отдельно показано сохранение пресета через "
            "Save Pipeline Config без инференса и без файлов изображений."
        ),
        "search_terms": [
            "rules", "custom rule", "tag rule", "region rules", "postprocessing",
            "filter tag sets", "merge tag sets", "preset", "pipeline config",
            "load config", "save config", "fixed evidence", "no models",
            "face", "eyes", "copy", "regex", "aggregate", "accessories",
            "bow", "ribbon", "правила", "пресет", "постобработка", "без моделей",
        ],
        "branches": [
            {"name": "custom_rule", "nodes": [1],
             "description": "WDV3CustomTagRule(1): rule_id=face-copy, phase=aggregate, anchors=regions/anchor_sources=face, source=self, target=parent, category=general, mode=selected, tag_regex='.*_eyes', action=copy, score=0.5, score_policy=max → custom_rules и postprocessing."},
            {"name": "preset_branch", "nodes": [3, 4, 5, 6, 7],
             "description": "WDV3LoadConfig(3, preset='Example: custom_rule_demo') → postprocessing в WDV3FilterTagSets(5); WDV3TagRuleExample(4) даёт фиксированные оценки → FilterTagSets(5) → MergeTagSets(6) → Inspect(7)."},
            {"name": "custom_rule_branch", "nodes": [1, 8, 9, 10, 11, 12],
             "description": "CustomTagRule(1).custom_rules → WDV3RegionRules(8, включая optional wd_view_enabled=false, padding_unit=px, padding_value=0.0, background_color='#FFFFFF') → WDV3TagRuleExample(9) → WDV3FilterTagSets(10) → WDV3MergeTagSets(11) → WDV3Inspect(12)."},
            {"name": "save_demo", "nodes": [1, 2],
             "description": "CustomTagRule(1).postprocessing → WDV3SaveConfig(2, preset_name=face_copy_demo, overwrite=false); при выполнении сохраняет пользовательский пресет, каталог примеров не перезаписывается."},
        ],
        "editable": [
            {"node_type": "WDV3CustomTagRule", "node_id": 1,
             "fields": ["rule_id", "enabled", "phase", "anchors", "anchor_sources", "depth", "source", "source_names", "reading_set", "target", "target_names", "category", "mode", "literal", "tag_regex", "action", "score", "score_policy"],
             "note": "Правило копирования тегов глаз от face к родителю; можно менять phase, target, regex и действие без загрузки моделей."},
            {"node_type": "WDV3RegionRules", "node_id": 8,
             "fields": ["general_threshold", "character_threshold", "remove_from_full", "remove_from_regions", "add_to_regions", "require_full_confirmation", "only_from_source", "allowed_tags", "full_image_only_tags", "child_tag_route", "tag_enabled", "wd_view_enabled", "padding_unit", "padding_value", "background_color"],
             "note": "Базовые правила и WD-view опции; подключение custom_rules включает цепочку."},
            {"node_type": "WDV3LoadConfig", "node_id": 3,
             "fields": ["preset"],
             "note": "Пресет 'Example: custom_rule_demo' читается из configs/custom_rule_demo.json; выход postprocessing подключён к FilterTagSets(5)."},
            {"node_type": "WDV3SaveConfig", "node_id": 2,
             "fields": ["preset_name", "overwrite"],
             "note": "Сохраняет пресет в пользовательской папке ComfyUI; пример не выполняет запись."},
        ],
        "constraints": [
            "Пример не загружает модели и не требует изображений: TagRuleExample использует фиксированные оценки body → face → eyes.",
            "Load Pipeline Config ищет 'Example: ...' в configs/ проекта; 'Saved: ...' — в пользовательской папке ComfyUI.",
            "WDV3SaveConfig при выполнении пишет файл пресета; каталог и исходные графы не изменяются.",
            "Правила Custom Tag Rule требуют уникальных rule_id в цепочке; Inspect показывает before/after и причины.",
        ],
        "dependencies": [
            "configs/custom_rule_demo.json (существует в репозитории).",
            "Модели не требуются; LoadImage отсутствует.",
        ],
        "result_parsing": {
            "outputs": {
                "results/tags/results_json": "MergeTagSets(6/11) выдаёт итоговые results, caption и JSON с before/after решениями.",
                "report": "Inspect(7/12) показывает выбранную стадию и причины правил.",
                "config_path": "SaveConfig(2) возвращает путь сохранённого пресета (при реальном выполнении).",
            },
            "example": (
                "import json; detail = json.loads(results_json[0]); "
                "detail['merged_tags']; detail['decisions']; "
                "detail['detectors']['face']"
            ),
            "fields": ["full_image", "detectors/regions", "merged_tags",
                       "decisions with rule_id/phase", "settings"],
            "preview": "Inspect показывает фиксированные оценки и результат переноса тегов; файлы не пишутся, кроме явного SaveConfig.",
        },
    },
}

# ---------------------------------------------------------------------------
# Model cards. ``required`` is a list of requirement groups: each group is a
# list of alternatives; an alternative may itself be a list of files that must
# all exist (e.g. tokenizer.json OR (vocab.json + merges.txt)).
# ``local_locations`` are directories relative to a search root; the catalog
# only checks presence/metadata and never downloads weights.
# ---------------------------------------------------------------------------

_BINGSU_REV = "53cc19de382014514d9d4038601d261a7faa9b7b"
_YOLO_DIRS = [
    "models/yolo", "models/wdv3/yolo",
    "models/ultralytics/bbox", "models/ultralytics/segm",
]
_WD_SMILING_LOCATIONS = lambda slug: [
    f"models/taggers/{slug}", f"models/taggers/SmilingWolf/{slug}",
    f"models/wdv3/taggers/{slug}", f"models/wdv3/taggers/SmilingWolf/{slug}",
]
_WD_ANIMETIMM_LOCATIONS = lambda slug: [
    f"models/taggers/animetimm/{slug}",
    f"models/wdv3/taggers/animetimm/{slug}",
]

_MODEL_CARD_DEFINITIONS = [
    {
        "id": "wd-vit-tagger-v3",
        "kind": "wd",
        "name": "SmilingWolf/wd-vit-tagger-v3",
        "title": "WD ViT tagger v3 (SmilingWolf)",
        "aliases": ["vit"],
        "url": "https://huggingface.co/SmilingWolf/wd-vit-tagger-v3",
        "license": "apache-2.0",
        "version": "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f",
        "revision": "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f",
        "published_at": "2024-03-04T20:10:38.000Z",
        "provenance": "SmilingWolf WD v3 timm; Scripts/tagger_models.json (снимок 2026-11-02), Hugging Face API проверен 2026-12-18",
        "local_locations": _WD_SMILING_LOCATIONS("wd-vit-tagger-v3"),
        "required": [["config.json"], ["selected_tags.csv"],
                     ["model.safetensors", "pytorch_model.bin"]],
        "capabilities": "Мульти-меточный WD v3 теггер: general/character/rating теги Danbooru для полного кадра и вырезок регионов.",
        "detects": ["Danbooru tags"],
        "search_terms": ["wd", "tagger", "wd v3", "vit", "danbooru", "anime",
                         "tags", "general", "character", "rating", "full frame"],
        "anime_suitability": "Высокая для Danbooru/аниме-тегов; не локализует объекты.",
        "limitations": [
            "Это теггер, а не детектор областей: не находит bow/ribbon или иные объекты самостоятельно.",
            "Нужны config.json, selected_tags.csv и веса model.safetensors/pytorch_model.bin.",
            "Локальное состояние проверяется по наличию файлов; inference в этом каталоге не выполняется.",
        ],
        "integration": "WDV3ModelLoader (alias vit)",
        "weights_file": "model.safetensors",
    },
    {
        "id": "wd-eva02-large-tagger-v3",
        "kind": "wd",
        "name": "SmilingWolf/wd-eva02-large-tagger-v3",
        "title": "WD EVA02-Large tagger v3 (SmilingWolf)",
        "aliases": ["big"],
        "url": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3",
        "license": "apache-2.0",
        "version": "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
        "revision": "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
        "published_at": "2024-07-28T20:45:54.000Z",
        "provenance": "SmilingWolf WD v3 timm; Scripts/tagger_models.json (снимок 2026-11-02), Hugging Face API проверен 2026-12-18",
        "local_locations": _WD_SMILING_LOCATIONS("wd-eva02-large-tagger-v3"),
        "required": [["config.json"], ["selected_tags.csv"],
                     ["model.safetensors", "pytorch_model.bin"]],
        "capabilities": "Более крупный WD v3 теггер (EVA02-Large) для тех же Danbooru-категорий.",
        "detects": ["Danbooru tags"],
        "search_terms": ["wd", "tagger", "wd v3", "eva02", "big", "danbooru",
                         "anime", "tags"],
        "anime_suitability": "Высокая для Danbooru/аниме-тегов; не локализует объекты.",
        "limitations": [
            "Теггер, не детектор аксессуаров; не локализует bow/ribbon.",
            "Требует больше памяти, чем ViT-вариант.",
            "Нужны локальные config.json, selected_tags.csv и веса.",
        ],
        "integration": "WDV3ModelLoader (alias big)",
        "weights_file": "model.safetensors",
    },
    {
        "id": "caformer-b36-dbv4-full",
        "kind": "wd",
        "name": "animetimm/caformer_b36.dbv4-full",
        "title": "AnimeTimm CAFormer B36 dbv4-full",
        "aliases": [],
        "url": "https://huggingface.co/animetimm/caformer_b36.dbv4-full",
        "license": "gpl-3.0",
        "version": "aac0699c88553d50eb673b41a81d8222936b22b2",
        "revision": "aac0699c88553d50eb673b41a81d8222936b22b2",
        "published_at": "2025-05-15T13:06:56.000Z",
        "provenance": "animetimm dbv4-full; Scripts/tagger_models.json (снимок 2026-11-02), Hugging Face API проверен 2026-12-18; локальный tagger-source.json",
        "local_locations": _WD_ANIMETIMM_LOCATIONS("caformer_b36.dbv4-full"),
        "required": [["config.json"], ["selected_tags.csv"], ["preprocess.json"],
                     ["model.safetensors", "pytorch_model.bin"]],
        "capabilities": "Теггер датасета danbooru-wdtagger-v4-w640-ws-full (dbv4-full), архитектура CAFormer B36.",
        "detects": ["Danbooru tags"],
        "search_terms": ["wd", "tagger", "animetimm", "dbv4-full", "caformer",
                         "caformer b36", "danbooru", "anime", "tags"],
        "anime_suitability": "Высокая для Danbooru v4; не локализует объекты.",
        "limitations": [
            "Лицензия GPL-3.0: проверить условия распространения/использования.",
            "Upstream-репозиторий gated (auto); локальная копия уже присутствует.",
            "Для не-SmilingWolf репозиториев нужен preprocess.json.",
            "Теггер, не детектор bow/ribbon.",
        ],
        "integration": "WDV3ModelLoader (repo_id animetimm/caformer_b36.dbv4-full)",
        "weights_file": "model.safetensors",
        "gated": "auto",
    },
    {
        "id": "convnextv2-huge-dbv4-full",
        "kind": "wd",
        "name": "animetimm/convnextv2_huge.dbv4-full",
        "title": "AnimeTimm ConvNeXtV2 Huge dbv4-full (Huge)",
        "aliases": [],
        "url": "https://huggingface.co/animetimm/convnextv2_huge.dbv4-full",
        "license": "gpl-3.0",
        "version": "18177355d1448a69bafb0410a0608e144f714e8b",
        "revision": "18177355d1448a69bafb0410a0608e144f714e8b",
        "published_at": "2025-09-29T07:17:54.000Z",
        "provenance": "animetimm dbv4-full; Scripts/tagger_models.json (снимок 2026-11-02), Hugging Face API проверен 2026-12-18; локальный tagger-source.json",
        "local_locations": _WD_ANIMETIMM_LOCATIONS("convnextv2_huge.dbv4-full"),
        "required": [["config.json"], ["selected_tags.csv"], ["preprocess.json"],
                     ["model.safetensors", "pytorch_model.bin"]],
        "capabilities": "Крупнейшая модель dbv4-full (ConvNeXtV2 Huge); целевой базовый теггер для пилота bow/ribbon.",
        "detects": ["Danbooru tags"],
        "search_terms": ["wd", "tagger", "animetimm", "dbv4-full", "convnextv2",
                         "convnextv2 huge", "huge", "danbooru", "anime", "tags"],
        "anime_suitability": "Высокая для Danbooru v4; не локализует объекты.",
        "limitations": [
            "Лицензия GPL-3.0: проверить условия использования.",
            "Upstream gated (auto); локальная копия уже присутствует.",
            "Требует много памяти; теггер, не детектор bow/ribbon.",
        ],
        "integration": "WDV3ModelLoader (repo_id animetimm/convnextv2_huge.dbv4-full)",
        "weights_file": "model.safetensors",
        "gated": "auto",
    },
    {
        "id": "yolo-face-yolov9c",
        "kind": "yolo",
        "name": "face_yolov9c.pt",
        "title": "YOLO face detector (Bingsu/adetailer)",
        "aliases": ["face_yolov9c.pt"],
        "url": "https://huggingface.co/Bingsu/adetailer",
        "license": "apache-2.0",
        "version": _BINGSU_REV,
        "revision": _BINGSU_REV,
        "provenance": "Bingsu/adetailer; Hugging Face API проверен 2026-12-18; локальный файл models/yolo/face_yolov9c.pt",
        "local_locations": _YOLO_DIRS,
        "required": [["face_yolov9c.pt"]],
        "capabilities": "Детекция лиц (bbox), один класс face; применяется в ADetailer-пайплайнах.",
        "detects": ["face"],
        "search_terms": ["yolo", "face", "face detector", "bbox", "adetailer",
                         "bingsu", "region detector"],
        "anime_suitability": "Используется в аниме-пайплайнах ADetailer; проверка на аниме-лицах ожидаема.",
        "limitations": [
            "Не детектирует bow/ribbon и другие аксессуары.",
            "Возвращает прямоугольные bbox-вырезки; маска не используется.",
            "Локальная готовность проверяется по файлу; точность не измерялась в этом каталоге.",
        ],
        "integration": "WDV3YOLODetector (model='face_yolov9c.pt', classes='0')",
    },
    {
        "id": "yolo-person-yolov8s-seg",
        "kind": "yolo",
        "name": "person_yolov8s-seg.pt",
        "title": "YOLOv8s-seg person detector (Bingsu/adetailer)",
        "aliases": ["person_yolov8s-seg.pt"],
        "url": "https://huggingface.co/Bingsu/adetailer",
        "license": "apache-2.0",
        "version": _BINGSU_REV,
        "revision": _BINGSU_REV,
        "provenance": "Bingsu/adetailer; Hugging Face API проверен 2026-12-18; локальный файл models/yolo/person_yolov8s-seg.pt",
        "local_locations": _YOLO_DIRS,
        "required": [["person_yolov8s-seg.pt"]],
        "capabilities": "Детекция person (класс 0 COCO) с seg-весами; WDV3 использует bbox-вырезки.",
        "detects": ["person"],
        "search_terms": ["yolo", "person", "person detector", "coco", "bbox",
                         "adetailer", "bingsu", "region detector"],
        "anime_suitability": "Общая person-детекция; для аниме-персонажей пригодность зависит от данных и не измерена здесь.",
        "limitations": [
            "Не детектирует bow/ribbon/аксессуары.",
            "Суффикс -seg не означает маску в WDV3: вырезка идёт по bbox.",
            "Локально установлен; примеры графов ссылаются на person_yolov8m-seg.pt.",
        ],
        "integration": "WDV3YOLODetector (model='person_yolov8s-seg.pt', classes='0')",
    },
    {
        "id": "yolo-person-yolov8m-seg",
        "kind": "yolo",
        "name": "person_yolov8m-seg.pt",
        "title": "YOLOv8m-seg person detector (Bingsu/adetailer, требуется графами)",
        "aliases": ["person_yolov8m-seg.pt"],
        "url": "https://huggingface.co/Bingsu/adetailer",
        "license": "apache-2.0",
        "version": _BINGSU_REV,
        "revision": _BINGSU_REV,
        "provenance": "Bingsu/adetailer; Hugging Face API проверен 2026-12-18",
        "local_locations": _YOLO_DIRS,
        "required": [["person_yolov8m-seg.pt"]],
        "capabilities": "Детекция person (класс 0 COCO) bbox; модель, выбранная в примерах pipeline_yolo/multi_yolo/evidence.",
        "detects": ["person"],
        "search_terms": ["yolo", "person", "person detector", "coco", "bbox",
                         "adetailer", "bingsu", "region detector", "missing"],
        "anime_suitability": "Общая person-детекция; пригодность на аниме не измерена здесь.",
        "limitations": [
            "Наличие проверяется по переданным корням. Веса person_yolov8s-seg.pt не заменяют эту модель.",
            "Не детектирует bow/ribbon.",
            "Для запуска графа нужно скачать файл из Bingsu/adetailer (или явно изменить профиль/модель).",
        ],
        "integration": "WDV3YOLODetector (model='person_yolov8m-seg.pt', classes='0')",
    },
    {
        "id": "yolo-yolov8x6-animeface",
        "kind": "yolo",
        "name": "yolov8x6_animeface.pt",
        "title": "YOLOv8x6 anime face detector (Fuyucchi)",
        "aliases": ["yolov8x6_animeface.pt"],
        "url": "https://huggingface.co/Fuyucchi/yolov8_animeface",
        "license": "agpl-3.0",
        "version": "b0841ce930453c0f23ceb8086d6554c17de5fe4a",
        "revision": "b0841ce930453c0f23ceb8086d6554c17de5fe4a",
        "provenance": "Fuyucchi/yolov8_animeface; Hugging Face API проверен 2026-12-18; локальный файл models/yolo/yolov8x6_animeface.pt",
        "local_locations": _YOLO_DIRS,
        "required": [["yolov8x6_animeface.pt"]],
        "capabilities": "Детекция аниме-лиц (bbox); на Hugging Face указаны mAP50≈0.953, Precision≈0.956, Recall≈0.919 (независимо не перепроверялись).",
        "detects": ["anime face"],
        "search_terms": ["yolo", "anime", "anime face", "face", "face detector",
                         "yolov8x6", "fuyucchi", "bbox"],
        "anime_suitability": "Специализирован на аниме-лицах.",
        "limitations": [
            "Лицензия AGPL-3.0: проверить условия использования.",
            "Детектирует только лица, не bow/ribbon и не аксессуары.",
            "Не выбран в пяти примерах графов; локально установлен.",
        ],
        "integration": "WDV3YOLODetector (model='yolov8x6_animeface.pt', classes='0')",
    },
    {
        "id": "sam3.1-unsloth",
        "kind": "sam",
        "name": "unsloth/sam3.1",
        "title": "SAM 3.1 text-prompted segmentation (unsloth/sam3.1)",
        "aliases": ["unsloth/sam3.1", "sam3.1"],
        "url": "https://huggingface.co/unsloth/sam3.1",
        "license": "other: SAM License (license_name=sam-license, производная facebook/sam3.1)",
        "license_url": "https://huggingface.co/unsloth/sam3.1/blob/main/LICENSE",
        "version": "cd3538905f98152ba184d2791fc5aa5d06e2ae45",
        "revision": "cd3538905f98152ba184d2791fc5aa5d06e2ae45",
        "published_at": "2026-10-20T06:43:36.000Z",
        "provenance": "unsloth/sam3.1 (transformers Sam3Model, base_model facebook/sam3.1); Hugging Face API и README проверены 2026-12-18; локальный models/sam3",
        "local_locations": ["models/sam3", "models/sam3/unsloth-sam3.1"],
        "required": [
            ["model.safetensors"],
            ["config.json"],
            ["processor_config.json", "preprocessor_config.json"],
            ["tokenizer.json", ["vocab.json", "merges.txt"]],
        ],
        "capabilities": "Promptable/open-vocabulary сегментация изображений по короткому текстовому запросу (например, 'person', 'cup'; можно пробовать 'bow' и 'ribbon'): возвращает маски, bbox и confidence.",
        "detects": ["open-vocabulary text prompts", "bow", "ribbon",
                    "accessories", "masks"],
        "search_terms": ["sam", "sam3", "sam 3.1", "sam3.1", "segmentation",
                         "text prompt", "prompt", "open vocabulary", "mask",
                         "bow", "ribbon", "accessories", "unsloth"],
        "anime_suitability": "Открытый словарь, но не специализирован на аниме-аксессуарах; точность для bow/ribbon не проверена и требует замера на данных.",
        "limitations": [
            "Не теггер: подтверждает область, но теги вырезок распознаёт WD; маска сама по себе не подтверждает тег.",
            "Текстовый prompt 'bow'/'ribbon' может не находить мелкие/сложные украшения или давать ложные маски; лицензия/точность требуют проверки на пилоте.",
            "Локально установлен BF16 model.safetensors (~1.68 GB); CPU-сегментация медленная, GPU предпочтительнее.",
            "Лицензия SAM License (не Apache/MIT): условия использования и атрибуция требуют ознакомления.",
            "Требуются config.json, processor_config.json и tokenizer (tokenizer.json либо vocab.json+merges.txt).",
        ],
        "integration": "WDV3SAMLoader (model='unsloth/sam3.1') + WDV3SAMSource(prompt='bow'|'ribbon')",
        "weights_file": "model.safetensors",
    },
    {
        "id": "sam3.1-facebook",
        "kind": "sam",
        "name": "facebook/sam3.1",
        "title": "SAM 3.1 upstream (facebook/sam3.1, gated)",
        "aliases": ["facebook/sam3.1"],
        "url": "https://huggingface.co/facebook/sam3.1",
        "license": "other: SAM License (license_name=sam-license)",
        "license_url": "https://huggingface.co/facebook/sam3.1",
        "version": "daa63191845a41281374e725f4c9e51c7a824460",
        "revision": "daa63191845a41281374e725f4c9e51c7a824460",
        "provenance": "Meta upstream; Hugging Face API проверен 2026-12-18; gated=manual, локально отсутствует",
        "local_locations": [],
        "required": [],
        "capabilities": "Официальный SAM 3.1 (checkpoint/sam3_video_model); открытый словарь текстовых запросов, включая потенциально bow/ribbon.",
        "detects": ["open-vocabulary text prompts", "bow", "ribbon", "masks"],
        "search_terms": ["sam", "sam3", "sam 3.1", "segmentation", "text prompt",
                         "open vocabulary", "mask", "bow", "ribbon", "facebook"],
        "anime_suitability": "Не специализирован на аниме; upstream требует принятия условий.",
        "limitations": [
            "Gated manual: требуется вход и принятие лицензии на Hugging Face; не установлен.",
            "Формат checkpoint sam3_video_model отличается от transformers-обёртки unsloth; для WDV3-ноды предпочтителен проверенный unsloth/sam3.1 при соблюдении SAM License.",
            "Не специализирован на bow/ribbon; точность не проверена.",
        ],
        "integration": "Внешний upstream-кандидат; не установлен и не подключается автоматически",
        "gated": "manual",
    },
    {
        "id": "civitai-head-accessories-99coins",
        "kind": "external",
        "name": "ADetailer Head Accessory Segmentation (99coins)",
        "title": "ADetailer Head Accessory Segmentation / 99coins (YOLOv8-seg, аниме)",
        "aliases": ["99coins_headWear_v20_seg.zip", "civitai:1089176"],
        "url": "https://civitai.com/models/1089176",
        "license": "Civitai model terms (custom): allowNoCredit=true, allowCommercialUse=[Image, RentCivit, Rent, Sell, SellMerge], allowDerivatives=true, allowDifferentLicense=true",
        "version": "1.0 (Civitai modelVersion id 1223231)",
        "revision": None,
        "provenance": "Civitai API model 1089176 проверен 2026-12-18; автор 99coins; обучение на 816 аниме-изображениях (по описанию карточки)",
        "local_locations": [],
        "required": [],
        "capabilities": "Сегментация головных аксессуаров аниме-персонажей: шляпы, повязки, украшения для волос, тиары, капюшоны, короны, ленты (ribbons) — по списку 'What Can Be Detected' карточки.",
        "detects": ["ribbons", "hair ornaments", "hats", "crowns",
                    "headbands", "tiaras"],
        "search_terms": ["ribbon", "ribbons", "hair ornament", "head accessory",
                         "headwear", "accessories", "anime", "adetailer",
                         "yolo", "segmentation", "civitai", "99coins"],
        "anime_suitability": "Обучен на 816 аниме-изображениях; точность на реалистичном стиле не проверена (указано в карточке).",
        "limitations": [
            "Нет отдельного класса bow: в карточке перечислены Ribbons и головные украшения; возможны ложные срабатывания на узлах/лентах.",
            "Поставляется ZIP-архивом 99coins_headWear_v20_seg.zip для ADetailer; это не готовый .pt для прямого выбора в WDV3 — требуется ручное извлечение, проверка формата/class ids и совместимости.",
            "Нестандартные условия Civitai (не SPDX): проверить лицензию и ограничения перед использованием.",
            "Не установлен и не скачивается каталогом автоматически; обнаружен только по внешней карточке.",
        ],
        "integration": "Внешний кандидат (ADetailer/внешний запуск); ручная проверка и адаптация",
        "manual_only": True,
    },
    {
        "id": "civitai-jewelry-detector-leopard9",
        "kind": "external",
        "name": "Jewelry detector (ADetailer) by leopard9",
        "title": "Jewelry detector (alpha, YOLO11s-seg, аниме-украшения)",
        "aliases": ["jewelryDetector_v021.pt", "civitai:2762281"],
        "url": "https://civitai.com/models/2762281",
        "license": "Civitai model terms (custom): allowNoCredit=true, allowCommercialUse=[Image, RentCivit, Rent, Sell, SellMerge], allowDerivatives=true, allowDifferentLicense=true",
        "version": "v0.2.1 (Civitai modelVersion id 3210637)",
        "revision": None,
        "provenance": "Civitai API model 2762281 проверен 2026-12-18; автор leopard9; описание содержит метрики alpha-валидации и список классов",
        "local_locations": [],
        "required": [],
        "capabilities": "YOLO11s-seg для аниме-украшений (ADetailer): классы gem_jewelry, loop_jewelry, bracelet, long_jewelry, ribbon_accessory, bell, emblem_accessory, necklace, heart_emblem, cross_emblem.",
        "detects": ["ribbon_accessory", "necklace", "bracelet", "gems",
                    "jewelry"],
        "search_terms": ["ribbon", "ribbon accessory", "jewelry", "accessories",
                         "anime", "adetailer", "yolo11", "segmentation",
                         "civitai", "leopard9"],
        "anime_suitability": "Обучен на аниме-стиле (screencap); автор отмечает, что для semi-realistic/stylized аниме пригодность неясна; alpha-версия.",
        "limitations": [
            "Alpha-версия, обучение примерно на 190 изображениях; валидация 34 изображения / 107 объектов: Box P=0.730, R=0.632, mAP50=0.685, mAP50-95=0.560.",
            "Тонкие ленты/цепочки и неоднозначные украшения могут пропускаться или классифицироваться неверно; отдельного класса bow нет.",
            "Файл jewelryDetector_v021.pt — YOLO .pt, но совместимость с WDV3YOLODetector (class ids, bbox-вырезки, обучение под ADetailer) требует ручной проверки.",
            "Условия Civitai не являются стандартной лицензией; проверить перед использованием.",
            "Не установлен и не скачивается каталогом автоматически.",
        ],
        "integration": "Внешний кандидат (ADetailer/внешний запуск); ручная проверка и адаптация",
        "manual_only": True,
    },
    {
        "id": "grounding-dino-base",
        "kind": "external",
        "name": "IDEA-Research/grounding-dino-base",
        "title": "Grounding DINO base (zero-shot object detection)",
        "aliases": ["grounding-dino-base"],
        "url": "https://huggingface.co/IDEA-Research/grounding-dino-base",
        "license": "apache-2.0",
        "version": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        "revision": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        "provenance": "IDEA-Research; Hugging Face API проверен 2026-12-18; локально отсутствует, в WDV3-графы не интегрирован",
        "local_locations": [],
        "required": [],
        "capabilities": "Zero-shot детекция bbox по текстовому запросу (потенциально 'bow', 'ribbon'), Apache-2.0.",
        "detects": ["open-vocabulary text prompts", "bow", "ribbon", "bbox"],
        "search_terms": ["zero-shot", "open vocabulary", "text prompt", "bow",
                         "ribbon", "accessories", "detection", "bbox",
                         "grounding dino", "external"],
        "anime_suitability": "Общая zero-shot модель; пригодность на аниме-аксессуарах не проверена.",
        "limitations": [
            "Не является нодой WDV3/ComfyUI: для использования нужен отдельный адаптер/исполнитель, что выходит за рамки известных операций оптимизатора.",
            "Не установлен; веса не скачивались.",
            "Не гарантирует детекцию bow/ribbon на аниме; требуется замер точности и стоимости.",
        ],
        "integration": "Внешний кандидат вне WDV3; не интегрирован",
        "manual_only": True,
    },
    {
        "id": "owlv2-base-patch16-ensemble",
        "kind": "external",
        "name": "google/owlv2-base-patch16-ensemble",
        "title": "OWLv2 base patch16 ensemble (zero-shot object detection)",
        "aliases": ["owlv2-base-patch16-ensemble"],
        "url": "https://huggingface.co/google/owlv2-base-patch16-ensemble",
        "license": "apache-2.0",
        "version": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "provenance": "Google; Hugging Face API проверен 2026-12-18; локально отсутствует, в WDV3-графы не интегрирован",
        "local_locations": [],
        "required": [],
        "capabilities": "Zero-shot детекция объектов по текстовым запросам (например, 'bow', 'ribbon'), Apache-2.0.",
        "detects": ["open-vocabulary text prompts", "bow", "ribbon", "bbox"],
        "search_terms": ["zero-shot", "open vocabulary", "text prompt", "bow",
                         "ribbon", "accessories", "detection", "bbox",
                         "owlv2", "owl", "external"],
        "anime_suitability": "Общая zero-shot модель; пригодность на аниме-аксессуарах не проверена.",
        "limitations": [
            "Не интегрирован в WDV3/ComfyUI: нужен отдельный адаптер/исполнитель.",
            "Не установлен; веса не скачивались.",
            "Точность и стоимость на аниме-аксессуарах требуют отдельного замера.",
        ],
        "integration": "Внешний кандидат вне WDV3; не интегрирован",
        "manual_only": True,
    },
    {
        "id": "fashionpedia-yolo8-recipe",
        "kind": "external",
        "name": "louisJLN/yolo8-fashionpedia",
        "title": "Fashionpedia YOLOv8 recipe (классы bow/ribbon, веса не опубликованы)",
        "aliases": ["yolo8-fashionpedia"],
        "url": "https://huggingface.co/louisJLN/yolo8-fashionpedia",
        "license": "mit (репозиторий); датасет detection-datasets/fashionpedia — cc-by-4.0",
        "version": "f98e49e0336097c355473cbb85e8187770820521",
        "revision": "f98e49e0336097c355473cbb85e8187770820521",
        "provenance": "louisJLN; Hugging Face API и tree/main проверены 2026-12-18: в репозитории только notebooks, fashionpedia.yaml, results/ и скрипты, весов .pt/.onnx нет",
        "local_locations": [],
        "required": [],
        "capabilities": "fashionpedia.yaml содержит классы bow (id 38) и ribbon (id 41) среди 46 классов Fashionpedia; репозиторий — рецепт обучения/разметки, а не готовый детектор.",
        "detects": ["bow", "ribbon"],
        "search_terms": ["fashionpedia", "bow", "ribbon", "classes", "yolo8",
                         "yolo", "detection", "training recipe", "research"],
        "anime_suitability": "Низкая: Fashionpedia — фотографии модной одежды, а не аниме-иллюстрации.",
        "limitations": [
            "Веса не опубликованы: в репозитории отсутствуют .pt/.onnx; это не готовый детектор для запуска.",
            "Требует собственного обучения/экспорта и проверки на аниме-данных.",
            "Классы bow/ribbon относятся к fashion-домену; переносимость на аниме не гарантирована.",
        ],
        "integration": "Только исследовательская карточка; не установлен и не пригоден для немедленного запуска",
        "manual_only": True,
        "usable_for_wdv3": False,
    },
]

_RESEARCH_NOTES = [
    {
        "topic": "bow_ribbon_accessory_detectors",
        "checked_at": CHECKED_AT,
        "no_weights_downloaded": True,
        "sources": [
            "https://huggingface.co/api/models?search=anime%20accessory&limit=25 (пусто)",
            "https://huggingface.co/api/models?search=ribbon%20detection&limit=25 (пусто)",
            "https://huggingface.co/api/models?search=accessories%20detection&limit=30 (пусто)",
            "https://huggingface.co/api/models?search=hair%20ornament&limit=30 (пусто)",
            "https://huggingface.co/api/models/Bingsu/adetailer (face/hand/person/deepfashion2; bow/ribbon нет)",
            "https://huggingface.co/api/models?author=deepghs&search=detect&limit=50 (face/head/censor/monochrome и др.; bow/ribbon-специализированного не найдено)",
            "https://civitai.com/api/v1/models/1089176 (ADetailer Head Accessory Segmentation, 99coins; Ribbons в списке)",
            "https://civitai.com/api/v1/models/2762281 (Jewelry detector alpha, leopard9; класс ribbon_accessory)",
            "https://civitai.com/api/v1/models?query=ribbon%20detector|bow%20detector|hair%20ornament%20yolo|anime%20accessory%20detector (выдача — LoRA/персонажи, не детекторы)",
            "https://huggingface.co/api/models/louisJLN/yolo8-fashionpedia и tree/main (классы bow=38, ribbon=41, но веса не опубликованы)",
            "https://huggingface.co/api/models/IDEA-Research/grounding-dino-base и google/owlv2-base-patch16-ensemble (zero-shot, вне WDV3)",
        ],
        "finding": (
            "Специализированных публичных YOLO-весов именно для bow/ribbon в аниме-стиле, "
            "готовых для WDV3YOLODetector и локально установленных, не найдено. "
            "Доступные маршруты: (1) SAM 3.1 с текстовыми prompt 'bow'/'ribbon' — локально "
            "установлен, но точность не гарантирована; (2) внешние Civitai-модели 99coins "
            "(Ribbons среди головных аксессуаров, ZIP/ADetailer, 816 аниме-изображений) и "
            "leopard9 (ribbon_accessory, alpha, ~190 изображений) — требуют ручного извлечения, "
            "проверки совместимости и соблюдения кастомных условий Civitai; (3) zero-shot "
            "Grounding DINO/OWLv2 — Apache-2.0, но не интегрированы в WDV3; (4) Fashionpedia "
            "содержит классы bow/ribbon, но репозиторий не публикует веса. Автоматическая "
            "установка и скачивание весов каталогом не выполняются."
        ),
    },
]

_WD_ALIAS_TO_REPO = {
    "vit": "SmilingWolf/wd-vit-tagger-v3",
    "big": "SmilingWolf/wd-eva02-large-tagger-v3",
}
_ALLOWED_NODE_TYPES = frozenset(_NODE_SCHEMAS)
_DETECTOR_KINDS = ("yolo", "sam", "external")


class CatalogError(ValueError):
    """Base error for invalid catalog requests."""


class UnknownExampleError(KeyError):
    """Raised when an example id is not part of the versioned catalog."""


class HashMismatchError(CatalogError):
    """Raised when an example file differs from the pinned sha256."""


# ---------------------------------------------------------------------------
# Filesystem helpers (read-only; no downloads, no writes).
# ---------------------------------------------------------------------------

def sha256_file(path):
    """Return the lowercase hex sha256 of ``path`` using chunked reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def example_checksums():
    """Return pinned/actual sha256 records for the five example graphs."""
    records = []
    for example_id, meta in _EXAMPLE_DEFINITIONS.items():
        path = EXAMPLES_DIR / meta["file"]
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        records.append({
            "id": example_id,
            "file": meta["file"],
            "path": str(path),
            "exists": exists,
            "pinned_sha256": meta["sha256"],
            "actual_sha256": actual,
            "matches": actual == meta["sha256"],
        })
    return records


def verify_examples():
    """Compare all originals with their pinned hashes without changing them."""
    records = example_checksums()
    return {
        "ok": all(row["exists"] and row["matches"] for row in records),
        "checked_at": CHECKED_AT,
        "examples": records,
    }


# ---------------------------------------------------------------------------
# Graph parsing and validation.
# ---------------------------------------------------------------------------

def _diag(code, message, *, severity="error", **extra):
    row = {"code": code, "severity": severity, "message": message}
    row.update(extra)
    return row


def _expected_input_names(schema):
    if "dynamic_inputs" in schema:
        return None
    return [name for name, _type in schema["inputs"]]


def _expected_output_names(schema):
    return [name for name, _type in schema["outputs"]]


def _input_type(schema, slot):
    if "dynamic_inputs" in schema:
        return schema["dynamic_inputs"][1]
    inputs = schema["inputs"]
    return inputs[slot][1] if 0 <= slot < len(inputs) else None


def _output_type(schema, slot):
    outputs = schema["outputs"]
    return outputs[slot][1] if 0 <= slot < len(outputs) else None


def _parse_node(raw, index):
    if not isinstance(raw, dict):
        return None, _diag("unsupported_layout",
                           "Узел графа должен быть объектом.",
                           node_index=index)
    if "id" not in raw or "type" not in raw:
        return None, _diag("unsupported_layout",
                           "Узел графа не содержит id или type.",
                           node_index=index)
    node_id = raw["id"]
    node_type = raw["type"]
    schema = _NODE_SCHEMAS.get(node_type)
    widgets_raw = raw.get("widgets_values")
    if widgets_raw is None:
        widgets_raw = []
    elif not isinstance(widgets_raw, list):
        widgets_raw = [widgets_raw]
    widgets = {}
    if schema is not None:
        names = schema["widgets"]
        for position, name in enumerate(names):
            if position < len(widgets_raw):
                widgets[name] = widgets_raw[position]

    inputs = []
    for slot, item in enumerate(raw.get("inputs") or []):
        if isinstance(item, dict):
            inputs.append({
                "slot": slot,
                "name": item.get("name"),
                "type": item.get("type"),
                "link": item.get("link"),
            })
    outputs = []
    for slot, item in enumerate(raw.get("outputs") or []):
        if isinstance(item, dict):
            outputs.append({
                "slot": slot,
                "name": item.get("name"),
                "type": item.get("type"),
                "links": list(item.get("links") or []),
            })
    title = raw.get("title") or (schema["title"] if schema else node_type)
    node = {
        "id": node_id,
        "key": str(node_id),
        "type": node_type,
        "title": title,
        "known": schema is not None,
        "widgets": widgets,
        "raw_widgets": list(widgets_raw),
        "inputs": inputs,
        "outputs": outputs,
    }
    return node, None


def parse_graph(workflow):
    """Parse a UI workflow JSON snapshot and report structural diagnostics.

    Parsing never mutates ``workflow`` and never executes graph code.
    """
    diagnostics = []
    if not isinstance(workflow, dict):
        diagnostics.append(_diag("unsupported_layout",
                                 "Снимок графа должен быть JSON-объектом."))
        return {"format_ok": False, "version": None, "nodes": {},
                "links": [], "parameters": {}, "diagnostics": diagnostics}

    version = workflow.get("version")
    if version not in SUPPORTED_WORKFLOW_VERSIONS:
        diagnostics.append(_diag(
            "unsupported_workflow_version",
            f"Версия графа {version!r} не поддерживается; поддерживаются: "
            f"{list(SUPPORTED_WORKFLOW_VERSIONS)}.",
            version=version, supported=list(SUPPORTED_WORKFLOW_VERSIONS),
        ))
    nodes_raw = workflow.get("nodes")
    links_raw = workflow.get("links")
    if not isinstance(nodes_raw, list) or not isinstance(links_raw, list):
        diagnostics.append(_diag(
            "unsupported_layout",
            "Ожидаются массивы nodes и links в формате ComfyUI UI workflow.",
        ))
        return {"format_ok": False, "version": version, "nodes": {},
                "links": [], "parameters": {}, "diagnostics": diagnostics}

    nodes = {}
    parameters = {}
    for index, raw in enumerate(nodes_raw):
        node, error = _parse_node(raw, index)
        if error:
            diagnostics.append(error)
            continue
        key = node["key"]
        if key in nodes:
            diagnostics.append(_diag("duplicate_node_id",
                                     f"Повторяющийся id узла {node['id']}.",
                                     node_id=node["id"]))
            continue
        nodes[key] = node
        schema = _NODE_SCHEMAS.get(node["type"])
        title = node["title"]
        if schema is None:
            diagnostics.append(_diag(
                "unknown_node",
                f"Узел {node['id']} использует неизвестную операцию/тип "
                f"{node['type']!r}; снимок не может быть выполнен без "
                "явного профиля и кода.",
                node_id=node["id"], node_type=node["type"],
                operation=node["type"],
            ))
        else:
            widget_count = len(node["raw_widgets"])
            if widget_count not in schema["widget_lengths"]:
                diagnostics.append(_diag(
                    "unsupported_node_layout",
                    f"Узел {node['id']} ({node['type']}): неожиданное число "
                    f"widgets={widget_count}, ожидается "
                    f"{schema['widget_lengths']}.",
                    node_id=node["id"], node_type=node["type"],
                    widget_count=widget_count,
                    expected_widget_lengths=list(schema["widget_lengths"]),
                ))
            actual_inputs = [item["name"] for item in node["inputs"]]
            if "dynamic_inputs" in schema:
                prefix, expected_type = schema["dynamic_inputs"]
                pattern = re.compile(r"^" + re.escape(prefix) + r"\d+$")
                bad = [name for name in actual_inputs
                       if not isinstance(name, str) or not pattern.match(name)]
                if bad or not actual_inputs:
                    diagnostics.append(_diag(
                        "unsupported_node_layout",
                        f"Узел {node['id']} ({node['type']}): входы "
                        f"{actual_inputs!r} не соответствуют динамическим "
                        f"входам {prefix}<n>.",
                        node_id=node["id"], node_type=node["type"],
                        inputs=actual_inputs,
                    ))
                for item in node["inputs"]:
                    if item.get("type") != expected_type:
                        diagnostics.append(_diag(
                            "type_mismatch",
                            f"Узел {node['id']} ({node['type']}): вход "
                            f"{item['name']} имеет тип {item.get('type')!r}, "
                            f"ожидается {expected_type!r}.",
                            node_id=node["id"], node_type=node["type"],
                            slot=item["slot"], expected=expected_type,
                            actual=item.get("type"),
                        ))
            else:
                expected_inputs = _expected_input_names(schema)
                if actual_inputs != expected_inputs[:len(actual_inputs)] or \
                        len(actual_inputs) > len(expected_inputs):
                    diagnostics.append(_diag(
                        "unsupported_node_layout",
                        f"Узел {node['id']} ({node['type']}): входы "
                        f"{actual_inputs!r} не совпадают со схемой "
                        f"{expected_inputs!r}.",
                        node_id=node["id"], node_type=node["type"],
                        inputs=actual_inputs, expected_inputs=expected_inputs,
                    ))
                for item in node["inputs"]:
                    if item["slot"] < len(schema["inputs"]):
                        expected_type = schema["inputs"][item["slot"]][1]
                        if item.get("type") != expected_type:
                            diagnostics.append(_diag(
                                "type_mismatch",
                                f"Узел {node['id']} ({node['type']}): вход "
                                f"{item['name']} имеет тип "
                                f"{item.get('type')!r}, ожидается "
                                f"{expected_type!r}.",
                                node_id=node["id"], node_type=node["type"],
                                slot=item["slot"], expected=expected_type,
                                actual=item.get("type"),
                            ))
            actual_outputs = [item["name"] for item in node["outputs"]]
            expected_outputs = _expected_output_names(schema)
            if actual_outputs != expected_outputs[:len(actual_outputs)] or \
                    len(actual_outputs) > len(expected_outputs):
                diagnostics.append(_diag(
                    "unsupported_node_layout",
                    f"Узел {node['id']} ({node['type']}): выходы "
                    f"{actual_outputs!r} не совпадают со схемой "
                    f"{expected_outputs!r}.",
                    node_id=node["id"], node_type=node["type"],
                    outputs=actual_outputs,
                    expected_outputs=expected_outputs,
                ))
            for item in node["outputs"]:
                if item["slot"] < len(schema["outputs"]):
                    expected_type = schema["outputs"][item["slot"]][1]
                    if item.get("type") != expected_type:
                        diagnostics.append(_diag(
                            "type_mismatch",
                            f"Узел {node['id']} ({node['type']}): выход "
                            f"{item['name']} имеет тип "
                            f"{item.get('type')!r}, ожидается "
                            f"{expected_type!r}.",
                            node_id=node["id"], node_type=node["type"],
                            slot=item["slot"], expected=expected_type,
                            actual=item.get("type"), direction="output",
                        ))
        if node["widgets"]:
            parameters[key] = {
                "node_id": node["id"],
                "type": node["type"],
                "title": title,
                "values": dict(node["widgets"]),
            }

    links = []
    seen_link_ids = set()
    for index, raw in enumerate(links_raw):
        if not isinstance(raw, (list, tuple)) or len(raw) != 6:
            diagnostics.append(_diag(
                "unsupported_layout",
                "Связь графа должна быть массивом из 6 элементов "
                "[id, from_node, from_slot, to_node, to_slot, type].",
                link_index=index,
            ))
            continue
        link_id, from_node, from_slot, to_node, to_slot, link_type = raw
        if link_id in seen_link_ids:
            diagnostics.append(_diag("duplicate_link_id",
                                     f"Повторяющийся id связи {link_id}.",
                                     link_id=link_id))
        seen_link_ids.add(link_id)
        links.append({
            "id": link_id,
            "from_node": from_node,
            "from_slot": from_slot,
            "to_node": to_node,
            "to_slot": to_slot,
            "type": link_type,
        })
        src = nodes.get(str(from_node))
        dst = nodes.get(str(to_node))
        if src is None or dst is None:
            diagnostics.append(_diag(
                "dangling_link",
                f"Связь {link_id} ссылается на отсутствующий узел "
                f"({from_node} → {to_node}).",
                link_id=link_id, from_node=from_node, to_node=to_node,
            ))
            continue
        if not isinstance(from_slot, int) or not isinstance(to_slot, int):
            diagnostics.append(_diag(
                "unsupported_layout",
                f"Связь {link_id}: слоты должны быть целыми числами.",
                link_id=link_id,
            ))
            continue
        src_schema = _NODE_SCHEMAS.get(src["type"])
        dst_schema = _NODE_SCHEMAS.get(dst["type"])
        if src_schema is None or dst_schema is None:
            # Unknown node already blocks the snapshot; skip link typing.
            continue
        if from_slot < 0 or from_slot >= len(src_schema["outputs"]):
            diagnostics.append(_diag(
                "dangling_link",
                f"Связь {link_id}: узел {from_node} ({src['type']}) не имеет "
                f"выхода со слотом {from_slot}.",
                link_id=link_id, node_id=from_node, slot=from_slot,
            ))
            continue
        if "dynamic_inputs" in dst_schema:
            if to_slot < 0 or to_slot >= len(dst["inputs"]):
                diagnostics.append(_diag(
                    "dangling_link",
                    f"Связь {link_id}: узел {to_node} ({dst['type']}) не имеет "
                    f"входа со слотом {to_slot}.",
                    link_id=link_id, node_id=to_node, slot=to_slot,
                ))
                continue
            expected_input_type = dst_schema["dynamic_inputs"][1]
        else:
            if to_slot < 0 or to_slot >= len(dst_schema["inputs"]):
                diagnostics.append(_diag(
                    "dangling_link",
                    f"Связь {link_id}: узел {to_node} ({dst['type']}) не имеет "
                    f"входа со слотом {to_slot}.",
                    link_id=link_id, node_id=to_node, slot=to_slot,
                ))
                continue
            expected_input_type = _input_type(dst_schema, to_slot)
        expected_output_type = _output_type(src_schema, from_slot)
        if link_type != expected_output_type or \
                link_type != expected_input_type:
            diagnostics.append(_diag(
                "type_mismatch",
                f"Связь {link_id} имеет тип {link_type!r}; ожидается "
                f"{expected_output_type!r} от {src['type']} и "
                f"{expected_input_type!r} у {dst['type']}.",
                link_id=link_id, link_type=link_type,
                expected_output=expected_output_type,
                expected_input=expected_input_type,
            ))
        if to_slot >= len(dst["inputs"]):
            diagnostics.append(_diag(
                "dangling_link",
                f"Связь {link_id}: фактический узел {to_node} ({dst['type']}) "
                f"не содержит входа со слотом {to_slot}.",
                link_id=link_id, node_id=to_node, slot=to_slot,
            ))
        elif dst["inputs"][to_slot].get("link") != link_id:
            diagnostics.append(_diag(
                "unsupported_node_layout",
                f"Связь {link_id} не совпадает со ссылкой входа "
                f"{to_node}.{to_slot}.",
                link_id=link_id, node_id=to_node, slot=to_slot,
                input_link=dst["inputs"][to_slot].get("link"),
            ))
        if from_slot >= len(src["outputs"]) or \
                link_id not in (src["outputs"][from_slot].get("links") or []):
            diagnostics.append(_diag(
                "unsupported_node_layout",
                f"Связь {link_id} не совпадает со списком ссылок выхода "
                f"{from_node}.{from_slot}.",
                link_id=link_id, node_id=from_node, slot=from_slot,
                output_links=(src["outputs"][from_slot].get("links")
                              if from_slot < len(src["outputs"]) else None),
            ))

    source_owners = {}
    for node in nodes.values():
        if node["type"] in ("WDV3YOLODetector", "WDV3SAMSource"):
            name = node["widgets"].get("source_name")
            if name:
                source_owners.setdefault(name, []).append(
                    {"node_id": node["id"], "node_type": node["type"]})
    for name, owners in source_owners.items():
        if len(owners) > 1:
            diagnostics.append(_diag(
                "duplicate_source_name",
                f"Имя источника {name!r} повторяется в узлах "
                f"{[o['node_id'] for o in owners]}; имена должны быть "
                "уникальны в одном графе.",
                source_name=name, owners=owners,
            ))

    return {
        "format_ok": True,
        "version": version,
        "nodes": nodes,
        "links": links,
        "parameters": parameters,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Versioned example access.
# ---------------------------------------------------------------------------

def _example_meta(example_id):
    if example_id not in _EXAMPLE_DEFINITIONS:
        raise UnknownExampleError(
            f"Неизвестный пример {example_id!r}; доступны: "
            f"{sorted(_EXAMPLE_DEFINITIONS)}")
    return _EXAMPLE_DEFINITIONS[example_id]


def _public_example_meta(example_id, meta):
    return {
        "id": example_id,
        "file": meta["file"],
        "title": meta["title"],
        "purpose": meta["purpose"],
        "sha256": meta["sha256"],
        "branches": deepcopy(meta["branches"]),
        "editable": deepcopy(meta["editable"]),
        "constraints": list(meta["constraints"]),
        "dependencies": list(meta["dependencies"]),
        "result_parsing": deepcopy(meta["result_parsing"]),
    }


def example_integrity(example_id):
    """Return sha256 status for one example."""
    meta = _example_meta(example_id)
    for row in example_checksums():
        if row["id"] == example_id:
            return row
    # pragma: no cover - defensive, definitions and checksums iterate together
    raise UnknownExampleError(example_id)


def list_examples(*, verify_hash=False):
    """Return metadata cards for the five versioned examples.

    With ``verify_hash=True`` the original files are hashed and a mismatch
    raises :class:`HashMismatchError`.
    """
    examples = []
    for example_id, meta in _EXAMPLE_DEFINITIONS.items():
        integrity = example_integrity(example_id)
        if verify_hash and not (integrity["exists"] and integrity["matches"]):
            raise HashMismatchError(
                f"{meta['file']}: sha256 {integrity['actual_sha256']} не "
                f"совпадает с закреплённым {meta['sha256']}")
        row = _public_example_meta(example_id, meta)
        row["integrity"] = integrity
        row["search_terms"] = list(meta["search_terms"])
        examples.append(row)
    return examples


def load_example(example_id, *, verify_hash=True):
    """Load one original example, its pinned metadata and parsed graph."""
    meta = _example_meta(example_id)
    path = EXAMPLES_DIR / meta["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Пример не найден: {path}")
    actual = sha256_file(path)
    if verify_hash and actual != meta["sha256"]:
        raise HashMismatchError(
            f"{meta['file']}: sha256 {actual} не совпадает с закреплённым "
            f"{meta['sha256']}")
    workflow = json.loads(path.read_text(encoding="utf-8"))
    graph = parse_graph(workflow)
    row = _public_example_meta(example_id, meta)
    row.update({
        "path": str(path),
        "actual_sha256": actual,
        "hash_ok": actual == meta["sha256"],
        "integrity": {
            "id": example_id, "file": meta["file"], "path": str(path),
            "exists": True, "pinned_sha256": meta["sha256"],
            "actual_sha256": actual, "matches": actual == meta["sha256"],
        },
        "graph": graph,
    })
    return row


# ---------------------------------------------------------------------------
# Model cards and local installation status.
# ---------------------------------------------------------------------------

def _root_list(value):
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value if item is not None]


def resolve_roots(roots=None, comfyui_root=None):
    """Return ordered search roots for project files and a ComfyUI install.

    ``comfyui_root`` is the directory that contains ``models/``. The catalog
    already knows the ComfyUI layout ``models/wdv3/yolo`` and
    ``models/wdv3/taggers``; passing the root lets it check those files
    together with the project root without hardcoding absolute paths. With
    ``roots=None`` the project root is searched first; if roots are supplied
    they are used (plus the project root only when no root was given).
    Duplicate paths are omitted while preserving order.
    """
    base = _root_list(roots)
    comfy = _root_list(comfyui_root)
    if not base:
        base = [ROOT]
    result = []
    seen = set()
    for path in [*base, *comfy]:
        key = str(path.resolve() if path.exists() else path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _normalize_roots(roots, comfyui_root=None):
    return resolve_roots(roots, comfyui_root)


def _public_card(card):
    return deepcopy(card)


def _resolve_card(identifier):
    if not isinstance(identifier, str) or not identifier.strip():
        return None
    wanted = identifier.strip()
    wanted_lower = wanted.casefold()
    for card in _MODEL_CARD_DEFINITIONS:
        names = [card["id"], card["name"], *card.get("aliases", [])]
        if any(wanted_lower == str(name).casefold() for name in names):
            return card
    return None


def _load_verification(verification):
    if verification is None:
        return {}
    if isinstance(verification, (str, Path)):
        path = Path(verification)
        if not path.is_file():
            raise FileNotFoundError(f"Манифест проверки не найден: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(verification, dict):
        data = verification
    else:
        raise TypeError("verification должен быть словарём или путём к JSON")
    if isinstance(data.get("models"), dict):
        data = data["models"]
    if not isinstance(data, dict):
        raise ValueError("Манифест проверки должен быть JSON-объектом")
    return data


def _verification_entry(manifest, card):
    if not isinstance(manifest, dict):
        return None
    names = [card["id"], card["name"], *card.get("aliases", [])]
    for key in manifest:
        if any(str(key).casefold() == str(name).casefold()
               for name in names):
            value = manifest[key]
            return value if isinstance(value, dict) else None
    return None


def _requirement_text(group):
    if isinstance(group, str):
        return group
    parts = []
    for alternative in group:
        if isinstance(alternative, (list, tuple)):
            parts.append("+".join(alternative))
        else:
            parts.append(str(alternative))
    return " или ".join(parts)


def _requirement_groups(required):
    return [list(group) if isinstance(group, list) else [group]
            for group in required]


def _group_satisfied(directory, group):
    for alternative in group:
        files = alternative if isinstance(alternative, list) else [alternative]
        if all((directory / name).is_file() for name in files):
            return True
    return False


def _require_any_file(directory, group):
    for alternative in group:
        files = alternative if isinstance(alternative, list) else [alternative]
        if any((directory / name).is_file() for name in files):
            return True
    return False


def _hash_verification(card, location, entry):
    """Check manifest hashes against installed files (read-only)."""
    if not entry:
        return {"state": "unverified", "checked": False, "hash_checked": False,
                "hash_ok": None, "files": {}, "classes_or_prompts": None,
                "compatibility": None, "cost": None, "source": None}
    hash_results = {}
    files_map = entry.get("files")
    if isinstance(files_map, dict):
        for rel_name, expected in files_map.items():
            path = location / rel_name
            actual = sha256_file(path) if path.is_file() else None
            hash_results[rel_name] = {
                "expected": expected,
                "actual": actual,
                "matches": actual is not None and
                str(expected).casefold() == actual.casefold(),
            }
    single_expected = entry.get("weights_sha256", entry.get("sha256"))
    if single_expected is not None:
        file_name = entry.get("weights_file") or card.get("weights_file")
        if not file_name:
            if isinstance(card.get("required"), list) and card["required"]:
                first = card["required"][0]
                first = first[0] if isinstance(first, list) else first
                file_name = first[0] if isinstance(first, list) else first
        if file_name:
            path = location / file_name
            actual = sha256_file(path) if path.is_file() else None
            hash_results[str(file_name)] = {
                "expected": single_expected,
                "actual": actual,
                "matches": actual is not None and
                str(single_expected).casefold() == actual.casefold(),
            }
    hash_checked = bool(hash_results)
    hash_ok = (all(row["matches"] for row in hash_results.values())
               if hash_checked else None)
    classes = entry.get("classes", entry.get("prompts"))
    compatibility = entry.get("compatibility")
    cost = entry.get("cost", entry.get("cost_by_measurement"))
    if hash_checked and hash_ok and compatibility is not False:
        state = "verified"
    elif (hash_checked and not hash_ok) or compatibility is False:
        state = "mismatch"
    else:
        state = "unverified"
    return {
        "state": state,
        "checked": True,
        "hash_checked": hash_checked,
        "hash_ok": hash_ok,
        "files": hash_results,
        "classes_or_prompts": deepcopy(classes),
        "compatibility": deepcopy(compatibility),
        "cost": deepcopy(cost),
        "source": entry.get("source"),
        "notes": entry.get("notes"),
    }


def _unknowns(card, verification):
    unknown = []
    if verification["state"] not in ("verified", "mismatch"):
        unknown.append("weights_sha256")
    if verification.get("classes_or_prompts") is None:
        unknown.append("classes_or_prompts")
    if verification.get("compatibility") is None:
        unknown.append("compatibility")
    if verification.get("cost") is None:
        unknown.append("cost_by_measurement")
    if not card.get("revision"):
        unknown.append("revision")
    return unknown


def model_status(card_or_identifier, *, roots=None, verification=None,
                 comfyui_root=None):
    """Compute discovered/installed/incomplete/verified status for a model.

    Files are only checked under ``roots`` and optional ``comfyui_root``;
    nothing is downloaded or written.
    """
    if isinstance(card_or_identifier, dict) and "id" in card_or_identifier:
        card = card_or_identifier
    else:
        card = _resolve_card(card_or_identifier)
        if card is None:
            raise KeyError(f"Неизвестная карточка модели: {card_or_identifier!r}")
    search_roots = _normalize_roots(roots, comfyui_root)
    manifest = _load_verification(verification)
    entry = _verification_entry(manifest, card) if verification is not None \
        else None

    required = card.get("required") or []
    locations = card.get("local_locations") or []
    installed_location = None
    partial = []
    expected = []
    for root in search_roots:
        for location_name in locations:
            directory = root / location_name
            expected.append(str(directory))
            if not required:
                continue
            if not directory.is_dir():
                continue
            groups = _requirement_groups(required)
            satisfied = all(_group_satisfied(directory, group)
                            for group in groups)
            if satisfied and installed_location is None:
                installed_location = (root, location_name, directory)
            elif not satisfied and any(_require_any_file(directory, group)
                                       for group in groups):
                missing = [_requirement_text(group) for group in groups
                           if not _group_satisfied(directory, group)]
                present = []
                for group in groups:
                    for alternative in group:
                        files = (alternative if isinstance(alternative, list)
                                 else [alternative])
                        present.extend(name for name in files
                                       if (directory / name).is_file())
                partial.append({
                    "root": str(root),
                    "location": location_name,
                    "path": str(directory),
                    "missing_requirements": missing,
                    "present_files": sorted(set(present)),
                })

    missing_requirements = []
    if required and installed_location is None:
        groups = _requirement_groups(required)
        missing_requirements = [_requirement_text(group) for group in groups]

    if not required and not locations:
        kind_of_install = "external"
    else:
        kind_of_install = None

    if installed_location is not None:
        root, location_name, directory = installed_location
        verify = _hash_verification(card, directory, entry)
        if verify["state"] == "verified":
            state = "verified"
        else:
            state = "installed"
        installed = True
        ready = verify["state"] != "mismatch"
        present_files = []
        for group in _requirement_groups(required):
            for alternative in group:
                files = (alternative if isinstance(alternative, list)
                         else [alternative])
                for name in files:
                    if (directory / name).is_file():
                        present_files.append(name)
        location_path = str(directory)
        location_rel = location_name
    elif partial:
        state = "incomplete"
        installed = False
        ready = False
        verify = {"state": "not_installed", "checked": False,
                  "hash_checked": False, "hash_ok": None, "files": {},
                  "classes_or_prompts": None, "compatibility": None,
                  "cost": None, "source": None}
        present_files = sorted({name for row in partial
                                for name in row["present_files"]})
        location_path = partial[0]["path"]
        location_rel = partial[0]["location"]
        missing_requirements = partial[0]["missing_requirements"]
    else:
        state = "discovered"
        installed = False
        ready = False
        verify = {"state": "not_applicable" if kind_of_install == "external"
                  else "not_installed",
                  "checked": False, "hash_checked": False, "hash_ok": None,
                  "files": {}, "classes_or_prompts": None,
                  "compatibility": None, "cost": None, "source": None}
        if verification is not None and entry and kind_of_install == "external":
            # External discoveries are cards, not local installs: still allow
            # recording manifest metadata for traceability, never verifying
            # local readiness.
            verify["state"] = "not_installed"
        present_files = []
        location_path = None
        location_rel = None

    unknown = _unknowns(card, verify)
    result = _public_card(card)
    result.update({
        "discovered": True,
        "state": state,
        "installed": installed,
        "verified": state == "verified",
        "ready": ready,
        "usable_for_wdv3": card.get("usable_for_wdv3",
                                     card.get("kind") != "external"),
        "local_install_expected": bool(required),
        "location": location_path,
        "location_relative": location_rel,
        "roots": [str(root) for root in search_roots],
        "expected_locations": expected,
        "present_files": sorted(set(present_files)),
        "missing_requirements": missing_requirements,
        "partial_locations": partial,
        "verification": verify,
        "unknowns": unknown,
    })
    return result


def list_model_cards(kind=None, *, roots=None, verification=None,
                     comfyui_root=None):
    """Return all model cards enriched with local status."""
    cards = []
    for card in _MODEL_CARD_DEFINITIONS:
        if kind is not None and card["kind"] != kind:
            continue
        cards.append(model_status(card, roots=roots, verification=verification,
                                  comfyui_root=comfyui_root))
    return cards


def get_model_card(identifier, *, roots=None, verification=None,
                   comfyui_root=None):
    """Return one enriched model card by id, repo name or file alias."""
    card = _resolve_card(identifier)
    if card is None:
        raise KeyError(f"Неизвестная карточка модели: {identifier!r}")
    return model_status(card, roots=roots, verification=verification,
                        comfyui_root=comfyui_root)


def research_notes():
    """Return external research notes (bow/ribbon accessory detectors)."""
    return deepcopy(_RESEARCH_NOTES)


# ---------------------------------------------------------------------------
# Snapshot compatibility diagnostics.
# ---------------------------------------------------------------------------

def _installed_suggestions(kind, *, roots, verification, comfyui_root=None,
                           exclude=None):
    suggestions = []
    for card in list_model_cards(kind=kind, roots=roots,
                                 verification=verification,
                                 comfyui_root=comfyui_root):
        if exclude and card["id"] == exclude:
            continue
        if card["ready"]:
            suggestions.append({
                "id": card["id"], "name": card["name"],
                "state": card["state"], "location": card["location"],
                "note": "Кандидат требует явного изменения графа; "
                        "автоматическая замена запрещена.",
            })
    return suggestions


def _check_path(directory, files):
    directory = Path(directory)
    if not directory.is_dir():
        return False, [str(directory)]
    missing = [name for name in files if not (directory / name).is_file()]
    return not missing, missing


def _model_diagnostics(parsed, *, roots, verification, comfyui_root=None):
    diagnostics = []
    models = []
    search_roots = _normalize_roots(roots, comfyui_root)
    for node in parsed["nodes"].values():
        ntype = node["type"]
        widgets = node["widgets"]
        node_id = node["id"]
        if ntype == "WDV3ModelLoader":
            identifier = (widgets.get("repo_id") or widgets.get("model") or "")
            local_path = widgets.get("local_model_path") or ""
            if local_path:
                base = Path(local_path)
                candidates = ([base] if base.is_absolute()
                              else [root / base for root in search_roots])
                found = None
                missing = None
                for candidate in candidates:
                    ok, miss = _check_path(
                        candidate, ["config.json", "selected_tags.csv"])
                    weights_ok = any(
                        (candidate / name).is_file()
                        for name in ("model.safetensors", "pytorch_model.bin"))
                    if ok and weights_ok:
                        found = candidate
                        break
                    missing = miss + ([] if weights_ok else
                                      ["model.safetensors|pytorch_model.bin"])
                if found is None:
                    diagnostics.append(_diag(
                        "missing_model",
                        f"Узел {node_id}: локальный путь WD-модели "
                        f"{local_path!r} неполон или отсутствует; требуется "
                        "config.json, selected_tags.csv и веса.",
                        node_id=node_id, node_type=ntype,
                        model=identifier or local_path, kind="wd",
                        reason="local_model_path_incomplete",
                        missing_requirements=missing or [],
                        suggestions=[], auto_substituted=False,
                    ))
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "local_model_path",
                        "model": local_path, "card_id": None,
                        "state": "discovered", "ready": False,
                        "location": None,
                    })
                else:
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "local_model_path",
                        "model": local_path, "card_id": None,
                        "state": "installed", "ready": True,
                        "location": str(found),
                    })
                continue
            card = _resolve_card(identifier)
            if card is None or card["kind"] != "wd":
                diagnostics.append(_diag(
                    "unknown_model",
                    f"Узел {node_id}: WD-модель {identifier!r} отсутствует в "
                    "каталоге; неизвестную модель нельзя считать доступной.",
                    node_id=node_id, node_type=ntype, model=identifier,
                    kind="wd",
                    suggestions=_installed_suggestions(
                        "wd", roots=roots, verification=verification,
                        comfyui_root=comfyui_root),
                    auto_substituted=False,
                ))
                models.append({
                    "node_id": node_id, "node_type": ntype,
                    "parameter": "model", "model": identifier,
                    "card_id": None, "state": "unknown", "ready": False,
                    "location": None,
                })
                continue
            status = model_status(card, roots=roots, verification=verification,
                                  comfyui_root=comfyui_root)
            models.append({
                "node_id": node_id, "node_type": ntype,
                "parameter": "model", "model": identifier,
                "card_id": status["id"], "state": status["state"],
                "ready": status["ready"], "location": status["location"],
            })
            if status["verification"]["state"] == "mismatch":
                diagnostics.append(_diag(
                    "model_verification_failed",
                    f"Узел {node_id}: проверка WD-модели {status['name']} "
                    "не пройдена (хеш/совместимость не совпали).",
                    node_id=node_id, node_type=ntype, model=identifier,
                    card_id=status["id"], verification=status["verification"],
                ))
            elif not status["ready"]:
                diagnostics.append(_diag(
                    "missing_model",
                    f"Узел {node_id}: WD-модель {status['name']} "
                    f"({identifier!r}) не готова (состояние "
                    f"{status['state']}); отсутствуют: "
                    f"{status['missing_requirements']}.",
                    node_id=node_id, node_type=ntype, model=identifier,
                    card_id=status["id"], kind="wd", state=status["state"],
                    missing_requirements=status["missing_requirements"],
                    expected_locations=status["expected_locations"],
                    suggestions=_installed_suggestions(
                        "wd", roots=roots, verification=verification,
                        comfyui_root=comfyui_root, exclude=status["id"]),
                    auto_substituted=False,
                ))
            elif status["state"] == "installed":
                diagnostics.append(_diag(
                    "model_not_verified",
                    f"Узел {node_id}: WD-модель {status['name']} установлена, "
                    "но хеш весов/классы/совместимость не подтверждены "
                    "манифестом проверки.",
                    severity="warning", node_id=node_id, node_type=ntype,
                    model=identifier, card_id=status["id"],
                    verification=status["verification"]["state"],
                ))
        elif ntype == "WDV3YOLODetector":
            model_name = widgets.get("model") or ""
            custom_path = widgets.get("custom_model_path") or ""
            source_name = widgets.get("source_name") or ""
            if custom_path:
                base = Path(custom_path)
                candidates = ([base] if base.is_absolute()
                              else [root / base for root in search_roots])
                found = next((c for c in candidates if c.is_file()), None)
                if found is None:
                    diagnostics.append(_diag(
                        "missing_model",
                        f"Узел {node_id}: custom_model_path {custom_path!r} "
                        "не найден.",
                        node_id=node_id, node_type=ntype, model=custom_path,
                        source_name=source_name, kind="yolo",
                        reason="custom_model_path_missing",
                        suggestions=_installed_suggestions(
                            "yolo", roots=roots, verification=verification,
                            comfyui_root=comfyui_root),
                        auto_substituted=False,
                    ))
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "custom_model_path",
                        "model": custom_path, "card_id": None,
                        "state": "discovered", "ready": False,
                        "location": None,
                    })
                else:
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "custom_model_path",
                        "model": custom_path, "card_id": None,
                        "state": "installed", "ready": True,
                        "location": str(found),
                    })
                continue
            card = _resolve_card(model_name)
            if card is None:
                local_found = None
                for root in search_roots:
                    for location_name in _YOLO_DIRS:
                        candidate = root / location_name / model_name
                        if model_name and candidate.is_file():
                            local_found = candidate
                            break
                    if local_found is not None:
                        break
                if local_found is not None:
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "model", "model": model_name,
                        "card_id": None, "state": "installed", "ready": True,
                        "location": str(local_found),
                    })
                    diagnostics.append(_diag(
                        "uncatalogued_model",
                        f"Узел {node_id}: YOLO-файл {model_name!r} найден "
                        "локально, но отсутствует в каталоге карточек; "
                        "классы и совместимость не проверены.",
                        severity="warning", node_id=node_id,
                        node_type=ntype, model=model_name,
                        source_name=source_name, kind="yolo",
                    ))
                    continue
                diagnostics.append(_diag(
                    "unknown_model",
                    f"Узел {node_id}: YOLO-модель {model_name!r} отсутствует "
                    "в каталоге и локально; классы/совместимость неизвестны.",
                    node_id=node_id, node_type=ntype, model=model_name,
                    source_name=source_name, kind="yolo",
                    suggestions=_installed_suggestions(
                        "yolo", roots=roots, verification=verification,
                        comfyui_root=comfyui_root),
                    auto_substituted=False,
                ))
                models.append({
                    "node_id": node_id, "node_type": ntype,
                    "parameter": "model", "model": model_name,
                    "card_id": None, "state": "unknown", "ready": False,
                    "location": None,
                })
                continue
            if card["kind"] != "yolo":
                diagnostics.append(_diag(
                    "unknown_model",
                    f"Узел {node_id}: {model_name!r} не является YOLO-"
                    "карточкой.",
                    node_id=node_id, node_type=ntype, model=model_name,
                    card_id=card["id"], source_name=source_name,
                    kind="yolo", suggestions=[], auto_substituted=False,
                ))
                models.append({
                    "node_id": node_id, "node_type": ntype,
                    "parameter": "model", "model": model_name,
                    "card_id": card["id"], "state": "unknown",
                    "ready": False, "location": None,
                })
                continue
            status = model_status(card, roots=roots, verification=verification,
                                  comfyui_root=comfyui_root)
            models.append({
                "node_id": node_id, "node_type": ntype,
                "parameter": "model", "model": model_name,
                "card_id": status["id"], "state": status["state"],
                "ready": status["ready"], "location": status["location"],
            })
            if status["verification"]["state"] == "mismatch":
                diagnostics.append(_diag(
                    "model_verification_failed",
                    f"Узел {node_id}: проверка YOLO-модели {status['name']} "
                    "не пройдена.",
                    node_id=node_id, node_type=ntype, model=model_name,
                    card_id=status["id"], verification=status["verification"],
                ))
            elif not status["ready"]:
                diagnostics.append(_diag(
                    "missing_model",
                    f"Узел {node_id}: YOLO-модель {status['name']} "
                    f"({model_name!r}) не готова (состояние "
                    f"{status['state']}); отсутствуют: "
                    f"{status['missing_requirements']}. Молчаливая замена на "
                    "другую модель запрещена.",
                    node_id=node_id, node_type=ntype, model=model_name,
                    card_id=status["id"], source_name=source_name,
                    kind="yolo", state=status["state"],
                    missing_requirements=status["missing_requirements"],
                    expected_locations=status["expected_locations"],
                    suggestions=_installed_suggestions(
                        "yolo", roots=roots, verification=verification,
                        comfyui_root=comfyui_root, exclude=status["id"]),
                    auto_substituted=False,
                ))
            elif status["state"] == "installed":
                diagnostics.append(_diag(
                    "model_not_verified",
                    f"Узел {node_id}: YOLO-модель {status['name']} установлена, "
                    "но хеш весов/классы/совместимость не подтверждены "
                    "манифестом проверки.",
                    severity="warning", node_id=node_id, node_type=ntype,
                    model=model_name, card_id=status["id"],
                    verification=status["verification"]["state"],
                ))
        elif ntype == "WDV3SAMLoader":
            identifier = widgets.get("model") or ""
            local_path = widgets.get("local_model_path") or ""
            if local_path:
                base = Path(local_path)
                candidates = ([base] if base.is_absolute()
                              else [root / base for root in search_roots])
                found = None
                missing = None
                for candidate in candidates:
                    ok, miss = _check_path(candidate, ["config.json"])
                    weights_ok = (candidate / "model.safetensors").is_file()
                    if ok and weights_ok:
                        found = candidate
                        break
                    missing = miss + ([] if weights_ok else ["model.safetensors"])
                if found is None:
                    diagnostics.append(_diag(
                        "missing_model",
                        f"Узел {node_id}: локальный путь SAM {local_path!r} "
                        "неполон или отсутствует.",
                        node_id=node_id, node_type=ntype,
                        model=identifier or local_path, kind="sam",
                        reason="local_model_path_incomplete",
                        missing_requirements=missing or [],
                        suggestions=_installed_suggestions(
                            "sam", roots=roots, verification=verification,
                            comfyui_root=comfyui_root),
                        auto_substituted=False,
                    ))
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "local_model_path",
                        "model": local_path, "card_id": None,
                        "state": "discovered", "ready": False,
                        "location": None,
                    })
                else:
                    models.append({
                        "node_id": node_id, "node_type": ntype,
                        "parameter": "local_model_path",
                        "model": local_path, "card_id": None,
                        "state": "installed", "ready": True,
                        "location": str(found),
                    })
                continue
            card = _resolve_card(identifier)
            if card is None or card["kind"] != "sam":
                diagnostics.append(_diag(
                    "unknown_model",
                    f"Узел {node_id}: SAM-модель {identifier!r} отсутствует "
                    "в каталоге.",
                    node_id=node_id, node_type=ntype, model=identifier,
                    kind="sam",
                    suggestions=_installed_suggestions(
                        "sam", roots=roots, verification=verification,
                        comfyui_root=comfyui_root),
                    auto_substituted=False,
                ))
                models.append({
                    "node_id": node_id, "node_type": ntype,
                    "parameter": "model", "model": identifier,
                    "card_id": None, "state": "unknown", "ready": False,
                    "location": None,
                })
                continue
            status = model_status(card, roots=roots, verification=verification,
                                  comfyui_root=comfyui_root)
            models.append({
                "node_id": node_id, "node_type": ntype,
                "parameter": "model", "model": identifier,
                "card_id": status["id"], "state": status["state"],
                "ready": status["ready"], "location": status["location"],
            })
            if status["verification"]["state"] == "mismatch":
                diagnostics.append(_diag(
                    "model_verification_failed",
                    f"Узел {node_id}: проверка SAM-модели {status['name']} "
                    "не пройдена.",
                    node_id=node_id, node_type=ntype, model=identifier,
                    card_id=status["id"], verification=status["verification"],
                ))
            elif not status["ready"]:
                diagnostics.append(_diag(
                    "missing_model",
                    f"Узел {node_id}: SAM-модель {status['name']} "
                    f"({identifier!r}) не готова (состояние "
                    f"{status['state']}); отсутствуют: "
                    f"{status['missing_requirements']}.",
                    node_id=node_id, node_type=ntype, model=identifier,
                    card_id=status["id"], kind="sam", state=status["state"],
                    missing_requirements=status["missing_requirements"],
                    expected_locations=status["expected_locations"],
                    suggestions=_installed_suggestions(
                        "sam", roots=roots, verification=verification,
                        comfyui_root=comfyui_root, exclude=status["id"]),
                    auto_substituted=False,
                ))
            elif status["state"] == "installed":
                diagnostics.append(_diag(
                    "model_not_verified",
                    f"Узел {node_id}: SAM-модель {status['name']} установлена, "
                    "но хеш весов/классы/совместимость не подтверждены "
                    "манифестом проверки.",
                    severity="warning", node_id=node_id, node_type=ntype,
                    model=identifier, card_id=status["id"],
                    verification=status["verification"]["state"],
                ))
        elif ntype == "WDV3LoadConfig":
            preset = widgets.get("preset") or ""
            if preset.startswith("Example: "):
                name = preset[len("Example: "):].strip()
                path = ROOT / "configs" / f"{name}.json"
                if not path.is_file():
                    diagnostics.append(_diag(
                        "missing_dependency_file",
                        f"Узел {node_id}: пресет {preset!r} не найден в "
                        f"configs/{name}.json.",
                        node_id=node_id, node_type=ntype, preset=preset,
                        expected_path=str(path),
                    ))
            elif preset.startswith("Saved: "):
                diagnostics.append(_diag(
                    "unverified_preset",
                    f"Узел {node_id}: сохранённый пресет {preset!r} "
                    "находится в пользовательской папке ComfyUI и здесь "
                    "не проверяется.",
                    severity="warning", node_id=node_id, node_type=ntype,
                    preset=preset,
                ))
    return diagnostics, models


def diagnose_compatibility(snapshot=None, *, example_id=None, roots=None,
                           verification=None, comfyui_root=None):
    """Check a workflow snapshot for blockers without modifying it.

    ``snapshot`` may be a parsed workflow dict, a path to a JSON file, an
    example id or ``None`` with ``example_id``. The result always explains
    blockers; no model is substituted and no code is executed.
    """
    diagnostics = []
    workflow = None
    source_path = None
    resolved_example = example_id
    hash_ok = None

    if snapshot is None:
        if example_id is None:
            raise CatalogError("Нужен snapshot или example_id")
        meta = _example_meta(example_id)
        source_path = EXAMPLES_DIR / meta["file"]
        resolved_example = example_id
    elif isinstance(snapshot, str) and snapshot in _EXAMPLE_DEFINITIONS:
        meta = _example_meta(snapshot)
        source_path = EXAMPLES_DIR / meta["file"]
        resolved_example = snapshot
    elif isinstance(snapshot, (str, Path)):
        source_path = Path(snapshot)
    elif isinstance(snapshot, dict):
        if isinstance(snapshot.get("workflow"), dict):
            workflow = snapshot["workflow"]
            if resolved_example is None:
                resolved_example = snapshot.get("example_id")
        else:
            workflow = snapshot
    else:
        diagnostics.append(_diag(
            "unsupported_layout",
            "snapshot должен быть JSON-объектом, путём к файлу или id "
            "примера.",
        ))

    if source_path is not None:
        if not source_path.is_file():
            diagnostics.append(_diag(
                "snapshot_not_found",
                f"Файл снимка не найден: {source_path}",
                path=str(source_path),
            ))
        else:
            matched_example = None
            for eid, meta in _EXAMPLE_DEFINITIONS.items():
                if meta["file"] == source_path.name:
                    matched_example = eid
                    break
            if matched_example is not None:
                if resolved_example is None:
                    resolved_example = matched_example
                pinned = _EXAMPLE_DEFINITIONS[matched_example]["sha256"]
                actual = sha256_file(source_path)
                hash_ok = actual == pinned
                if not hash_ok:
                    diagnostics.append(_diag(
                        "example_hash_mismatch",
                        f"Контрольная сумма {source_path.name} изменилась: "
                        f"ожидается {pinned}, получено {actual}; исходный "
                        "пример должен оставаться неизменным.",
                        example_id=matched_example,
                        expected_sha256=pinned, actual_sha256=actual,
                        path=str(source_path),
                    ))
            try:
                workflow = json.loads(source_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                diagnostics.append(_diag(
                    "unsupported_layout",
                    f"Не удалось прочитать JSON снимка {source_path}: "
                    f"{error}",
                    path=str(source_path),
                ))
                workflow = None

    parsed = None
    models = []
    if workflow is not None:
        parsed = parse_graph(workflow)
        diagnostics.extend(parsed["diagnostics"])
        if parsed["format_ok"]:
            model_diags, models = _model_diagnostics(
                parsed, roots=roots, verification=verification,
                comfyui_root=comfyui_root)
            diagnostics.extend(model_diags)

    errors = [d for d in diagnostics if d["severity"] == "error"]
    warnings = [d for d in diagnostics if d["severity"] != "error"]
    return {
        "ok": not errors,
        "blocked": bool(errors),
        "checked_at": CHECKED_AT,
        "example_id": resolved_example,
        "source_path": str(source_path) if source_path is not None else None,
        "hash_ok": hash_ok,
        "version": parsed["version"] if parsed else None,
        "diagnostics": diagnostics,
        "errors": errors,
        "warnings": warnings,
        "models": models,
        "auto_substitutions": [],
    }


# ---------------------------------------------------------------------------
# Goal-based search over examples, model cards and research notes.
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "with", "of", "to", "in", "on",
    "и", "в", "на", "для", "с", "по", "или", "как", "что", "это",
})
_ACCESSORY_TERMS = frozenset({
    "bow", "bows", "ribbon", "ribbons", "accessory", "accessories",
    "hair", "ornament", "ornaments", "headwear",
    "украшение", "украшения", "аксессуар", "аксессуары",
    "бант", "банты", "лента", "ленты",
})


def _tokenize(text):
    tokens = re.findall(r"[0-9a-zа-яё]+(?:[-_][0-9a-zа-яё]+)*",
                        str(text).casefold())
    return [token for token in tokens if token not in _STOPWORDS]


def _token_matches(term_token, goal_token):
    if term_token == goal_token:
        return True
    if term_token + "s" == goal_token or goal_token + "s" == term_token:
        return True
    if min(len(term_token), len(goal_token)) < 4:
        return False
    return term_token[:4] == goal_token[:4]


def _term_matches(term, goal_cf, goal_tokens):
    term_cf = str(term).casefold().strip()
    if not term_cf:
        return False
    if " " in term_cf or "-" in term_cf or "_" in term_cf:
        if re.search(r"(?<![\w-])" + re.escape(term_cf) + r"(?![\w-])",
                     goal_cf):
            return True
    elif re.search(r"(?<![\w-])" + re.escape(term_cf) + r"(?![\w-])",
                   goal_cf):
        return True
    for term_token in _tokenize(term_cf):
        for goal_token in goal_tokens:
            if _token_matches(term_token, goal_token):
                return True
    return False


def _score_text(terms, haystack, goal_cf, goal_tokens):
    # ``haystack`` is kept in the signature for callers/tie-breaking context,
    # but only curated terms count: free text often mentions a tag in a
    # limitation sentence ("не детектирует bow/ribbon"), which must not make
    # an unrelated card look like a match.
    del haystack
    matched = []
    for term in terms:
        if _term_matches(term, goal_cf, goal_tokens) and \
                term not in matched:
            matched.append(str(term))
    return len(matched), matched


def _accessory_goal(goal_tokens):
    return any(_token_matches(term, token)
               for term in _ACCESSORY_TERMS for token in goal_tokens)


def search_catalog(goal, *, roots=None, verification=None,
                   comfyui_root=None,
                   include_external=True, include_examples=True,
                   include_models=True, include_research=True):
    """Search examples, models, external cards and research notes by goal.

    Results explain branches, editable parameters, constraints, dependencies
    and model readiness. Missing capabilities are reported explicitly; nothing
    is installed or substituted.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise CatalogError("Поисковый запрос goal должен быть непустой строкой")
    goal_cf = goal.casefold()
    goal_tokens = _tokenize(goal)
    if not goal_tokens:
        goal_tokens = [goal_cf.strip()]
    accessory_goal = _accessory_goal(goal_tokens)
    match_tokens = list(goal_tokens)
    if accessory_goal:
        # bow and ribbon are researched together: a query for one must show
        # cards and examples curated for the other without pretending their
        # classes are identical.
        for synonym in ("bow", "bows", "ribbon", "ribbons",
                        "accessory", "accessories"):
            if synonym not in match_tokens:
                match_tokens.append(synonym)

    examples = []
    if include_examples:
        for example_id, meta in _EXAMPLE_DEFINITIONS.items():
            haystack = " ".join([
                meta["title"], meta["purpose"],
                *[branch["description"] for branch in meta["branches"]],
                *[item["note"] for item in meta["editable"]],
                *meta["constraints"], *meta["dependencies"],
            ]).casefold()
            score, matched = _score_text(
                list(meta["search_terms"]) + [
                    branch["name"] for branch in meta["branches"]
                ] + [item["node_type"] for item in meta["editable"]],
                haystack, goal_cf, match_tokens)
            if score <= 0:
                continue
            integrity = example_integrity(example_id)
            row = _public_example_meta(example_id, meta)
            row["integrity"] = integrity
            row["match"] = {"score": score, "matched_terms": matched}
            examples.append(row)
        examples.sort(key=lambda row: (-row["match"]["score"],
                                       list(_EXAMPLE_DEFINITIONS).index(
                                           row["id"])))

    models = []
    if include_models:
        for card in _MODEL_CARD_DEFINITIONS:
            if not include_external and card["kind"] == "external":
                continue
            preferred_terms = [
                card["name"], card["id"], card["title"],
                *card.get("aliases", []), *card.get("search_terms", []),
                *card.get("detects", []),
            ]
            haystack = " ".join([
                card["title"], card["capabilities"],
                card.get("anime_suitability", ""),
                " ".join(card.get("limitations", [])),
            ]).casefold()
            score, matched = _score_text(preferred_terms, haystack, goal_cf,
                                         match_tokens)
            if score <= 0:
                continue
            status = model_status(card, roots=roots, verification=verification,
                                  comfyui_root=comfyui_root)
            status["match"] = {"score": score, "matched_terms": matched}
            models.append(status)
        models.sort(key=lambda row: (
            -row["match"]["score"],
            list(_MODEL_CARD_DEFINITIONS).index(next(
                c for c in _MODEL_CARD_DEFINITIONS if c["id"] == row["id"]))))

    research = []
    if include_research:
        for note in _RESEARCH_NOTES:
            note_text = " ".join([note["topic"], note["finding"]]).casefold()
            if accessory_goal or any(
                    _term_matches(token, note_text, _tokenize(note_text))
                    for token in goal_tokens):
                research.append(deepcopy(note))

    detector_options = {kind: [row["id"] for row in models
                               if row["kind"] == kind]
                        for kind in _DETECTOR_KINDS}
    route_summary = {
        "yolo_examples": [
            row["id"] for row in examples
            if any(item["node_type"] == "WDV3YOLODetector"
                   for item in row["editable"])
        ],
        "sam_examples": [
            row["id"] for row in examples
            if any(item["node_type"] in ("WDV3SAMLoader", "WDV3SAMSource")
                   for item in row["editable"])
        ],
        "crop_change_examples": [
            row["id"] for row in examples
            if any(item["node_type"] in ("WDV3SAMSource",
                                         "WDV3YOLODetector")
                   or "view_mode" in item.get("fields", [])
                   or "padding_px" in item.get("fields", [])
                   for item in row["editable"])
        ],
        "filter_examples": [
            row["id"] for row in examples
            if any(marker in " ".join(
                [row["purpose"]] +
                [b["name"] + " " + b["description"]
                 for b in row["branches"]]
            ).casefold() for marker in (
                "applyfilters", "apply filters", "filtertagssets",
                "filter tag sets", "customtagrule", "custom tag rule"))
        ],
    }
    missing_capabilities = []
    if accessory_goal:
        ss = next((row for row in models if row["kind"] == "sam"), None)
        external_rows = [row for row in models if row["kind"] == "external"
                         and row["id"] != "fashionpedia-yolo8-recipe"]
        missing_capabilities.append({
            "id": "specialized_anime_bow_ribbon_yolo",
            "available": False,
            "summary": (
                "Публичных специализированных YOLO-весов именно для "
                "bow/ribbon в аниме-стиле, готовых для WDV3YOLODetector и "
                "установленных локально, не найдено. Штатные YOLO-карты "
                "(face/person/animeface) не содержат классов bow/ribbon."
            ),
            "available_options": [
                {
                    "route": "sam_prompt",
                    "card_id": ss["id"] if ss else "sam3.1-unsloth",
                    "state": ss["state"] if ss else "discovered",
                    "cost": "локальный inference; точность на мелких "
                            "аксессуарах не гарантирована",
                    "note": "WDV3SAMSource с prompt='bow' или 'ribbon' "
                            "меняет вырезку (mask/bbox, padding) без "
                            "отдельного детектора.",
                },
                *[{
                    "route": "external_candidate",
                    "card_id": row["id"],
                    "state": row["state"],
                    "url": row["url"],
                    "license": row["license"],
                    "manual_only": row.get("manual_only", True),
                    "note": "Требует ручной проверки совместимости и "
                            "условий использования; автоматическая "
                            "установка не выполняется.",
                } for row in external_rows],
                {
                    "route": "research_recipe",
                    "card_id": "fashionpedia-yolo8-recipe",
                    "state": "discovered",
                    "note": "Классы bow/ribbon есть в Fashionpedia, но веса "
                            "не опубликованы; требуется обучение/проверка "
                            "на аниме-данных.",
                },
            ],
            "yolo_example_ids": [
                example_id for example_id, meta in _EXAMPLE_DEFINITIONS.items()
                if any(item["node_type"] == "WDV3YOLODetector"
                       for item in meta["editable"])
            ],
            "auto_install": False,
        })

    notes = [
        "Каталог только читает файлы и не скачивает/не устанавливает веса.",
        "Отсутствующая модель блокирует исполнение без молчаливой замены.",
    ]
    if accessory_goal:
        notes.append(
            "Для bow/ribbon сравните YOLO (при появлении совместимых весов), "
            "SAM-запрос и их комбинацию при фиксированных остальных "
            "параметрах; отдельно измерьте холодный запуск и повторную "
            "фильтрацию.")
    return {
        "goal": goal,
        "checked_at": CHECKED_AT,
        "tokens": goal_tokens,
        "examples": examples,
        "models": models,
        "detector_options": detector_options,
        "route_summary": route_summary,
        "research": research,
        "missing_capabilities": missing_capabilities,
        "notes": notes,
    }


def catalog_summary(*, roots=None, verification=None, comfyui_root=None):
    """Compact counts and readiness overview for callers such as MCP."""
    examples = list_examples()
    models = list_model_cards(roots=roots, verification=verification,
                              comfyui_root=comfyui_root)
    by_state = {}
    for card in models:
        by_state[card["state"]] = by_state.get(card["state"], 0) + 1
    return {
        "checked_at": CHECKED_AT,
        "examples_ok": all(row["integrity"]["matches"] and
                           row["integrity"]["exists"] for row in examples),
        "example_ids": [row["id"] for row in examples],
        "model_counts": dict(sorted(by_state.items())),
        "ready_models": [card["id"] for card in models if card["ready"]],
        "roots": [str(root) for root in _normalize_roots(roots, comfyui_root)],
    }


