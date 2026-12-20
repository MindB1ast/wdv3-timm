"""Editable local profile inputs for the existing Plan/Compute pipeline."""
import json

from comfy_api.latest import io

from .comfy_evidence import detector_path
from .comfy_input_help import string_input
from .comfy_persistent_runtime import normalize_inference
from .comfy_persistent_nodes import STORE, WDDatasetFiles
from .comfy_ui_nodes import FILES, MODEL, OPTIONS, RULES
from .Scripts.evidence import Bundle
from .Scripts.inference_plan import file_digest
from .Scripts.optimizer_parity import search_digest as inventory_digest, search_inventory
from .Scripts.tag_utils import parse_regex


YOLO = io.Custom("WDV3_PROFILE_YOLO")
PIN_HELP = "SHA-256 локального файла. При замене модели обновите контрольную сумму или очистите поле."


def _check(path, pin):
    if pin and file_digest(path) != pin:
        raise ValueError(f"Profile SHA-256 mismatch: {path.name}")


class WDProfileFiles(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="WDV3ProfileFiles", display_name="WDV3 Profile Files", category="WDV3/Dataset",
            description="Перед расчётом сверяет весь каталог search с закреплёнными путями и хешами. "
                        "Для обычной работы на других изображениях очистите search_digest.",
            inputs=[STORE.Input("calculation_store"), io.String.Input("search_digest", default="",
                    tooltip="SHA-256 списка файлов и контрольных сумм. Для сверки храните кэш вне search.")],
            outputs=[FILES.Output("files"), io.Int.Output("image_count")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, calculation_store, search_digest=""):
        if not search_digest:
            return WDDatasetFiles.execute(calculation_store)
        files = search_inventory(calculation_store["dataset_root"])
        if not files or inventory_digest(files) != search_digest:
            raise ValueError("Search directory or file hashes changed")
        result = WDDatasetFiles.execute(calculation_store)
        selection = result[0]
        if {path.relative_to(selection["root"]).as_posix() for path in selection["paths"]} != files.keys():
            raise ValueError("Dataset scan does not cover the exact search inputs")
        return result


class WDProfileYOLO(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="WDV3ProfileYOLO", display_name="WDV3 Profile YOLO", category="WDV3/Dataset",
            description="Один локальный детектор профиля. Подключите Region Tag Rules и передайте "
                        "цепочку sources в Profile Inference. Устройство общее с моделью WD.",
            inputs=[
                RULES.Input("rules"),
                io.Boolean.Input("enabled", default=True),
                io.String.Input("detector_name", default="person", tooltip="Уникальное имя источника, например face."),
                io.String.Input("model_path", default="person_yolov8s-seg.pt",
                                tooltip="Файл из models/wdv3/yolo или полный путь к локальным весам .pt/.pth."),
                io.Float.Input("confidence", default=.35, min=0, max=1, step=.01),
                string_input("classes", default="0"),
                io.Boolean.Input("inherit_general", default=False,
                                 tooltip="Вместо порога general в Region Tag Rules применять порог полного кадра."),
                io.Boolean.Input("inherit_character", default=False,
                                 tooltip="Вместо порога character в Region Tag Rules применять порог полного кадра."),
                io.String.Input("model_sha256", default="", tooltip=PIN_HELP),
                YOLO.Input("previous_sources", optional=True),
            ], outputs=[YOLO.Output("sources")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")  # Recheck local weights, including on an otherwise unchanged graph.

    @classmethod
    def execute(cls, rules, enabled, detector_name, model_path, confidence, classes,
                inherit_general, inherit_character, model_sha256, previous_sources=None):
        previous = list(previous_sources or [])
        if not enabled:
            return io.NodeOutput(previous)
        name = detector_name.strip()
        if not name or name == "full" or any(row["name"] == name for row in previous):
            raise ValueError("Expected a unique YOLO detector name other than full")
        ids = [int(item) for item in classes.split(",")]
        if min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct nonnegative YOLO classes")
        path = detector_path(model_path.strip()).expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix.lower() not in (".pt", ".pth"):
            raise ValueError("Expected local YOLO weights")
        _check(path, model_sha256)
        policy = dict(rules)
        if "children" in policy or "custom_rules" in policy:
            raise ValueError("Profile YOLO requires flat Region Tag Rules")
        if inherit_general:
            policy["region_gen_threshold"] = None
        if inherit_character:
            policy["region_char_threshold"] = None
        source = dict(name=name, kind="yolo", confidence=confidence, classes=ids, rules=policy,
                      model=dict(local_path=str(path), files={"weights": str(path)}, adapter="legacy-yolo-v1"))
        return io.NodeOutput([*previous, source])


class WDProfileInference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="WDV3ProfileInference", display_name="WDV3 Profile Inference", category="WDV3/Dataset",
            description="Пороги и фильтры полного кадра. Подключите Load Tagger Model и цепочку Profile YOLO. "
                        "Передайте inference и options в Plan Calculations, а options также в Apply Filters.",
            inputs=[
                MODEL.Input("wd_model"),
                io.Float.Input("general_threshold", default=.35, min=0, max=1, step=.01),
                io.Float.Input("character_threshold", default=.75, min=0, max=1, step=.01),
                string_input("remove_tags", default="", multiline=True),
                string_input("remove_tags_regex", default="", multiline=True),
                string_input("prefix_tags", default="", multiline=True),
                io.String.Input("weights_sha256", default="", tooltip=PIN_HELP),
                io.String.Input("labels_sha256", default="", tooltip=PIN_HELP),
                io.String.Input("preprocess_json", default="{}", multiline=True,
                                tooltip="Ожидаемые параметры подготовки WD. {} отключает сверку параметров."),
                YOLO.Input("sources", optional=True),
            ], outputs=[io.Custom("WDV3_INFERENCE").Output("inference"), OPTIONS.Output("options")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, wd_model, general_threshold, character_threshold, remove_tags, remove_tags_regex,
                prefix_tags, weights_sha256, labels_sha256, preprocess_json, sources=None):
        from .comfy_config import validate_config

        options = dict(general_threshold=general_threshold, character_threshold=character_threshold,
                       remove_tags=remove_tags, remove_tags_regex=parse_regex(remove_tags_regex),
                       prefix_tags=prefix_tags)
        validate_config(dict(schema_version=1, options=options))
        # Match CandidateExecutor's file-based identity, not the legacy runtime's
        # persistent_identity (which hashes the decoded label list differently).
        directory = wd_model.directory.resolve()
        profile = wd_model.metadata["profile"]
        expected = json.loads(preprocess_json)
        if not isinstance(expected, dict) or any(profile.get(k) != v for k, v in expected.items()):
            raise ValueError("WD preprocessing does not match the profile")
        weights = next((directory / f for f in ("model.safetensors", "pytorch_model.bin")
                        if (directory / f).is_file()), None)
        if weights is None:
            raise ValueError("Missing local WD weights")
        _check(weights, weights_sha256)
        _check(directory / "selected_tags.csv", labels_sha256)
        files = {f: str(directory / f) for f in ("config.json", "selected_tags.csv", "preprocess.json",
                                                "tagger-source.json") if (directory / f).is_file()}
        compute = {"device": str(wd_model.device)}
        wd = dict(model_id=wd_model.model_id, local_path=str(directory), compute=compute,
                  profile=profile, files=dict(files, weights=str(weights)))
        branches = [dict(row, model=dict(row["model"], compute=compute)) for row in sources or ()]
        inference = normalize_inference(dict(schema_version=1, wd=wd, sources=branches))
        return io.NodeOutput(inference, Bundle.pack("rules", options))


NODE_CLASSES = [WDProfileFiles, WDProfileYOLO, WDProfileInference]
