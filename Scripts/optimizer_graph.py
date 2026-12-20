"""Editable cohort workflow, built in memory without importing ComfyUI.

For parity run CandidateExecutor.run and the exported graph independently on
the same search-only tree, local weights and device, with separate empty stores.
Require both runs complete and exactly one report frame per expected relative
path. Compare each Python frame's parity with optimizer_parity.frame_signature
on the corresponding Export Report JSON frame (assets=report_path.parent).
Record missing, extra and duplicate paths and every differing signature field;
an empty selection or any difference leaves parity unconfirmed.
"""
import json

from manager.optimizer_contract import REGEX_RULE_FIELDS, validate_profile
from manager.optimizer_planner import policy_options

from .optimizer_export import _node
from .tagger_catalog import model_choices


def _rule_widgets(detector, options):
    rules, view = detector["rules"], detector["wd_view"]
    if view["padding_value"] > 16384:
        raise ValueError(f"{detector['name']}: padding exceeds Region Tag Rules limit")
    general, character = rules["region_gen_threshold"], rules["region_char_threshold"]
    return [
        options["general_threshold"] if general is None else general,
        options["character_threshold"] if character is None else character,
        ", ".join(rules["remove_tags_from_full"]),
        ", ".join(rules["remove_tags_from_region"]),
        ", ".join(f"{tag}:{score}" for tag, score in rules["add_tags_to_region"].items()),
        ", ".join(rules["exclude_from_region"]),
        ", ".join(rules["only_from_source"]),
        ", ".join(rules["allowed_tags"]),
        ", ".join(rules["full_image_only_tags"]),
        *("\n".join(rules[field]) for field in REGEX_RULE_FIELDS),
        "separate", True, True, view["padding_unit"], view["padding_value"],
        "#" + bytes(view["background_rgb"]).hex().upper(),
    ]


def build_graph(profile, *, dataset_root="", store_path="", output_directory="output/wdv3",
                wd_local_path="", yolo_models=None, device="cpu", mode="reuse", search_pin=None):
    """Return a ComfyUI 0.4 UI workflow. Bind YOLO paths by profile model_path.

    Relative YOLO filenames resolve in ComfyUI's model folders at execution.
    Explicit paths are local to the target machine. No preset or prior run needed.
    """
    profile = validate_profile(profile)
    if device not in ("cpu", "cuda") or mode not in ("reuse", "reuse_only", "refresh"):
        raise ValueError("Invalid local device or calculation mode")
    options = policy_options(profile)
    nodes, links = [], []

    def add(kind, pos, size, inputs, outputs, widgets, title=None):
        node = _node(len(nodes) + 1, kind, pos, inputs, outputs, widgets)
        node.update(order=len(nodes), size=size)
        if title:
            node["title"] = title
        nodes.append(node)
        return node

    def wire(source, target, name, output=0):
        port = source["outputs"][output]
        index, slot = next((i, s) for i, s in enumerate(target["inputs"]) if s["name"] == name)
        if slot["type"] != port["type"] or slot["link"] is not None:
            raise ValueError(f"Invalid connection to {name}")
        number = len(links) + 1
        links.append([number, source["id"], output, target["id"], index, port["type"]])
        slot["link"] = number
        port["links"] = (port["links"] or []) + [number]

    store = ("calculation_store", "WDV3_CALCULATION_STORE")
    files = ("files", "WDV3_FILES")
    model = ("wd_model", "WDV3_MODEL")
    rules = ("rules", "WDV3_RULES")
    sources = ("sources", "WDV3_PROFILE_YOLO")
    inference = ("inference", "WDV3_INFERENCE")
    policy = ("options", "WDV3_OPTIONS")
    plan = ("plan", "WDV3_CALCULATION_PLAN")
    evidence = ("evidence", "WDV3_EVIDENCE")
    results = ("results", "WDV3_RESULTS")
    cache = add("WDV3CalculationStore", [1080, 0], [430, 200], [], [store],
                [str(dataset_root), str(store_path), mode, ""])
    folder = add("WDV3ProfileFiles" if search_pin else "WDV3DatasetFiles",
                 [1580, 0], [360, 170], [store], [files, ("image_count", "INT")],
                 [search_pin] if search_pin else [True, 0, 0])
    wire(cache, folder, "calculation_store")

    tagger = profile["tagger"]
    selected = tagger["model"]
    choice, repo = (selected, "") if selected in model_choices() else ("vit", selected)
    wd = add("WDV3ModelLoader", [560, 0], [440, 220], [], [model, ("model_info", "STRING")],
             [choice, device, False, str(wd_local_path), repo])
    previous = None
    for i, detector in enumerate(profile["detectors"]):
        if detector["kind"] != "yolo":
            if detector["enabled"]:
                raise ValueError("The cohort graph supports WD and YOLO only")
            continue
        name, key = detector["name"], detector["model_path"]
        if name != name.strip() or name == "full":
            raise ValueError(f"Invalid YOLO source name: {name!r}")
        path = (yolo_models or {}).get(key, key)
        if not path or str(path).startswith("yolo:"):
            if detector["enabled"]:
                raise ValueError(f"Bind portable model {key} via yolo_models")
            path = ""
        y = 310 + i * 1200
        filters = add("WDV3RegionRules", [0, y], [490, 1120], [
            ("child_detectors", "WDV3_DETECTORS"), ("child_sam_model", "WDV3_SAM_MODEL"),
            ("child_sources", "WDV3_SAM_SOURCES"), ("local_operations", "WDV3_POSTPROCESSING"),
            ("aggregate_operations", "WDV3_POSTPROCESSING"), ("custom_rules", "WDV3_TAG_RULES"),
        ], [rules], _rule_widgets(detector, options), f"{name} · Region Tag Rules")
        branch = add("WDV3ProfileYOLO", [560, y], [440, 390],
                     [rules, ("previous_sources", sources[1])], [sources], [
                         detector["enabled"], name, str(path), detector["confidence"],
                         ", ".join(map(str, detector["classes"])),
                         detector["rules"]["region_gen_threshold"] is None,
                         detector["rules"]["region_char_threshold"] is None,
                         detector["model_sha256"] or "",
                     ], f"{name} · YOLO")
        wire(filters, branch, "rules")
        if previous:
            wire(previous, branch, "previous_sources")
        previous = branch

    settings = add("WDV3ProfileInference", [1080, 310], [430, 650],
                   [model, sources], [inference, policy], [
                       options["general_threshold"], options["character_threshold"],
                       options["remove_tags"], "\n".join(options["remove_tags_regex"]),
                       options["prefix_tags"], tagger["weights_sha256"] or "",
                       tagger["labels_sha256"] or "",
                       json.dumps(tagger["preprocess"], ensure_ascii=False, sort_keys=True),
                   ])
    wire(wd, settings, "wd_model")
    if previous:
        wire(previous, settings, "sources")
    planner = add("WDV3PlanCalculations", [1580, 310], [340, 260],
                  [store, inference, ("images", "IMAGE"), files, policy],
                  [plan, ("plan_json", "STRING")], ["[]"])
    wire(cache, planner, "calculation_store")
    wire(folder, planner, "files")
    wire(settings, planner, "inference")
    wire(settings, planner, "options", 1)
    compute = add("WDV3ComputeMissingEvidence", [2000, 310], [360, 140], [plan],
                  [evidence, ("run_report", "STRING"), ("evidence_refs", "STRING")], [])
    wire(planner, compute, "plan")
    apply = add("WDV3ApplyFilters", [2440, 310], [340, 160],
                [evidence, policy, ("detectors", "WDV3_DETECTORS"), ("sources", "WDV3_SAM_SOURCES")],
                [results, ("tags", "STRING"), ("results_json", "STRING")], [])
    wire(compute, apply, "evidence")
    wire(settings, apply, "options", 1)
    report = add("WDV3ExportReport", [2860, 310], [410, 260],
                 [("report", "WDV3_REPORT"), results],
                 [("json_path", "STRING"), ("html_path", "STRING"), ("txt_path", "STRING")],
                 [str(output_directory), "optimizer", True, False, True])
    wire(apply, report, "results")
    return dict(version=0.4, nodes=nodes, links=links, last_node_id=len(nodes),
                last_link_id=len(links), groups=[], config={}, extra={})
