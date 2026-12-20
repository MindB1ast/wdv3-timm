"""Export an optimizer candidate and compare its independent ComfyUI replay."""

import json
from io import BytesIO
from pathlib import Path, PurePosixPath
import re

from manager.optimizer_contract import HEX64, digest, validate_profile
from manager.optimizer_planner import policy_options

from .artifact_store import StoreError, atomic_write, canonical_bytes, sha256
from .inference_plan import file_digest, pixel_identity
from .optimizer_parity import frame_signature, search_digest, search_inventory


_TEMPLATE = Path(__file__).resolve().parents[1] / "examples/comfyui_wdv3_incremental_folder.json"
_PARTS = {"profile.json", "workflow.json"}
_SIGNATURES = {"pixels", "model", "tags", "regions", "rules"}


def portable_profile(profile):
    """Return a path-free CandidateExecutor profile and the server-side YOLO mapping."""
    portable = validate_profile(profile)
    portable.update(description="", metadata={})
    bindings = {}
    for detector in portable["detectors"]:
        if detector["kind"] == "yolo":
            key = "yolo:" + detector["name"]
            bindings[key] = detector["model_path"]
            detector["model_path"] = key
    return portable, bindings


def _node(node_id, kind, position, inputs, outputs, widgets):
    return dict(id=node_id, type=kind, pos=position, size=[340, 160], flags={}, mode=0,
                properties={"Node name for S&R": kind}, widgets_values=widgets,
                inputs=[dict(name=name, type=type_, link=None) for name, type_ in inputs],
                outputs=[dict(name=name, type=type_, links=None, slot_index=index)
                         for index, (name, type_) in enumerate(outputs)])


def build_graph(preset, *, dataset_root="", store_path="", output_directory=""):
    """Copy the existing staged workflow, replacing caption writes with a JSON report."""
    graph = json.loads(_TEMPLATE.read_bytes())
    nodes = {node["id"]: node for node in graph["nodes"] if node["id"] in (1, 3, 5, 6)}
    nodes[1]["widgets_values"] = [str(dataset_root), str(store_path), "reuse_only", ""]
    nodes[3]["pos"] = [420, 20]
    nodes[4] = _node(4, "WDV3LoadConfig", [20, 280], [], [
        ("options", "WDV3_OPTIONS"), ("detectors", "WDV3_DETECTORS"),
        ("sources", "WDV3_SAM_SOURCES"), ("sam_model", "WDV3_SAM_MODEL"),
        ("postprocessing", "WDV3_POSTPROCESSING"), ("calculation_store", "WDV3_CALCULATION_STORE"),
        ("inference", "WDV3_INFERENCE"),
    ], [preset])
    nodes[10] = _node(10, "WDV3ApplyFilters", [1250, 250],
                      [("evidence", "WDV3_EVIDENCE"), ("options", "WDV3_OPTIONS")],
                      [("results", "WDV3_RESULTS"), ("tags", "STRING"), ("results_json", "STRING")], [])
    nodes[11] = _node(11, "WDV3ExportReport", [1660, 250], [("results", "WDV3_RESULTS")],
                      [("json_path", "STRING"), ("html_path", "STRING"), ("txt_path", "STRING")],
                      [str(output_directory), "optimizer-parity", True, False, False])
    ordered = [nodes[node_id] for node_id in (1, 3, 4, 5, 6, 10, 11)]
    for order, node in enumerate(ordered):
        node["order"] = order
        for port in node["inputs"]:
            port["link"] = None
        for port in node["outputs"]:
            port["links"] = None
    links = []
    for source, output, target, input_ in (
        (1, 0, 3, "calculation_store"), (1, 0, 5, "calculation_store"),
        (3, 0, 5, "files"), (4, 6, 5, "inference"), (4, 0, 5, "options"),
        (5, 0, 6, "plan"), (6, 0, 10, "evidence"), (4, 0, 10, "options"),
        (10, 0, 11, "results"),
    ):
        port = nodes[source]["outputs"][output]
        index, slot = next((index, row) for index, row in enumerate(nodes[target]["inputs"])
                           if row["name"] == input_)
        if slot["type"] != port["type"]:
            raise StoreError("Incompatible staged workflow template")
        link_id = len(links) + 1
        links.append([link_id, source, output, target, index, slot["type"]])
        port["links"] = [*(port["links"] or []), link_id]
        slot["link"] = link_id
    return dict(graph, nodes=ordered, links=links, last_node_id=max(nodes),
                last_link_id=len(links))


def verify_cohort_inputs(dataset_root, search_frames):
    """Verify an isolated, exact search tree against an external operator projection.

    Call again immediately before queueing the graph. The projection, package,
    reports and both stores must live outside this tree.
    """
    if not isinstance(search_frames, (list, tuple)) or not search_frames:
        raise StoreError("Provide nonempty external search frames with id and image_sha256")
    expected = {}
    for frame in search_frames:
        if not isinstance(frame, dict):
            raise StoreError("Expected a search frame")
        name, pin = frame.get("id"), frame.get("image_sha256")
        if (not isinstance(name, str) or name in expected or "\\" in name or ":" in name
                or any(part in ("", ".", "..", ".wdv3") for part in name.split("/"))
                or PurePosixPath(name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                or not isinstance(pin, str) or not HEX64.fullmatch(pin)):
            raise StoreError("Invalid or duplicate search path or image SHA-256")
        expected[name] = pin
    actual = search_inventory(dataset_root, expected_names=expected)
    remaining = expected.keys() - actual.keys()
    if remaining:
        raise StoreError("Missing search files: " + ", ".join(sorted(remaining)))
    for name in actual:
        if actual[name] != expected[name]:
            raise StoreError("Search file SHA-256 mismatch: " + name)
    return expected


def _cohort_graph(profile, executor, dataset_root, store_path, output_directory, search_pin):
    from .optimizer_graph import build_graph as expanded_graph

    # Bind only active branches, using the executor's actual local files rather
    # than a profile alias, a model name or an aggregate inference identity.
    bindings = {}
    for detector in profile["detectors"]:
        if not detector["enabled"]:
            continue
        if detector["kind"] != "yolo" or not detector["model_sha256"]:
            raise StoreError("Cohort requires pinned YOLO weights for " + detector["name"])
        key = detector["model_path"]
        binding = executor.yolo_models.get(key)
        if not binding:
            raise StoreError("Missing local YOLO binding: " + detector["name"])
        path = Path(binding).resolve(strict=True)
        if (not path.is_file() or path.suffix.lower() not in (".pt", ".pth")
                or file_digest(path) != detector["model_sha256"]):
            raise StoreError("YOLO file or SHA-256 mismatch: " + detector["name"])
        bindings[key] = str(path)
    wd = executor.inference_settings(profile)["wd"]
    return expanded_graph(profile, dataset_root=dataset_root, store_path=store_path,
                          output_directory=output_directory, wd_local_path=wd["local_path"],
                          yolo_models=bindings, device=executor.device, search_pin=search_pin)


def export_candidate(directory, *, profile, previous, executor, dataset_root, store_path,
                     output_directory, name="WDV3 Optimizer Parity", mode="legacy", search_frames=None):
    """Export legacy preset replay or a self-contained local ``cohort_final`` graph.

    For cohort_final supply the sealed search projection, use an external
    ComfyUI store distinct from Python's, retain the manifest SHA-256 externally,
    and pass that pin and projection to compare_export after both independent runs.
    """
    if mode not in ("legacy", "cohort_final") or (mode == "legacy" and search_frames is not None):
        raise StoreError("Select cohort_final for an explicit search projection")
    original = validate_profile(profile)
    dataset_root, store_path, output_directory = (
        Path(path).resolve() for path in (dataset_root, store_path, output_directory)
    )
    if not dataset_root.is_dir() or any(
        path.is_relative_to(dataset_root) or dataset_root.is_relative_to(path)
        for path in (store_path, output_directory)
    ):
        raise StoreError("Provide a dataset directory and explicit cache and report directories")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _-]{0,80}", name):
        raise StoreError("Invalid export name")
    if (not isinstance(previous, dict) or set(previous) != {"version_id", "digest"}
            or type(previous["version_id"]) is not int or previous["version_id"] < 1
            or not isinstance(previous["digest"], str) or not HEX64.fullmatch(previous["digest"])):
        raise StoreError("Provide the recorded predecessor profile version and digest")
    portable, _ = portable_profile(original)
    payloads = {"profile.json": portable}
    if mode == "cohort_final":
        if Path(directory).resolve().is_relative_to(dataset_root):
            raise StoreError("Export outside the search directory")
        if (executor.store is None or executor.store.dataset_root != dataset_root
                or executor.store.root == store_path or executor.store.root.is_relative_to(dataset_root)):
            raise StoreError("Use the same search tree and independent Python and ComfyUI stores")
        inputs = verify_cohort_inputs(dataset_root, search_frames)
        pin = search_digest(inputs)
        payloads["workflow.json"] = _cohort_graph(original, executor, dataset_root, store_path, output_directory, pin)
        metadata = dict(schema_version=2, mode=mode, search_digest=pin)
    else:
        preset_name = name + "-" + digest(original)[:12]
        preset_path = preset_name + ".json"
        payloads[preset_path] = dict(schema_version=1, options=policy_options(original),
                                     inference=executor.inference_settings(original))
        payloads["workflow.json"] = build_graph("Saved: " + preset_name, dataset_root=dataset_root,
                                                store_path=store_path, output_directory=output_directory)
        metadata = dict(schema_version=1, preset=preset_path)
    data = {filename: canonical_bytes(payload) + b"\n" for filename, payload in payloads.items()}
    manifest = dict(**metadata, profile_digest=digest(original), portable_digest=digest(portable),
                    previous=dict(previous), files={
                        filename: sha256(content) for filename, content in data.items()})
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=False)
    for filename, content in data.items():
        atomic_write(target / filename, content, create_only=True)
    atomic_write(target / "manifest.json", canonical_bytes(manifest) + b"\n", create_only=True)
    return manifest


def read_export(directory, *, manifest_sha256=None):
    """Verify all exported bytes before returning the manifest to an internal caller."""
    directory = Path(directory)
    raw = (directory / "manifest.json").read_bytes()
    if manifest_sha256 is not None and sha256(raw) != manifest_sha256:
        raise StoreError("Optimizer manifest changed")
    manifest = json.loads(raw)
    if manifest["schema_version"] == 2:
        if (manifest.get("mode") != "cohort_final" or "preset" in manifest
                or not HEX64.fullmatch(manifest.get("search_digest", ""))
                or set(manifest["files"]) != _PARTS):
            raise StoreError("Invalid cohort export manifest")
    elif manifest["schema_version"] == 1:
        preset = manifest["preset"]
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _-]{0,100}\.json", preset)
                or preset in _PARTS | {"manifest.json"} or set(manifest["files"]) != _PARTS | {preset}):
            raise StoreError("Invalid optimizer export manifest")
    else:
        raise StoreError("Invalid optimizer export manifest")
    for name, checksum in manifest["files"].items():
        if sha256((directory / name).read_bytes()) != checksum:
            raise StoreError("Optimizer export file changed: " + name)
    profile = validate_profile(json.loads((directory / "profile.json").read_bytes()))
    if digest(profile) != manifest["portable_digest"]:
        raise StoreError("Portable profile digest mismatch")
    return manifest


def compare_export(directory, python_result, report_path, *, manifest_sha256=None, search_frames=None):
    """Compare CandidateExecutor.run output with the graph's Export Report report.json.

    Cohort callers must supply the original external manifest pin and the same
    [{id, image_sha256}, ...] projection used for export, not a rescan of the
    current dataset. Signature agreement alone does not establish independent runs.
    """
    try:
        manifest = read_export(directory, manifest_sha256=manifest_sha256)
        if (python_result["complete"] is not True
                or python_result["plan"]["profile_digest"] not in
                (manifest["profile_digest"], manifest["portable_digest"])):
            raise StoreError("Missing complete Python result for the exported profile")
        expected = {}
        for frame_id, frame in python_result["frames"].items():
            signature = frame["parity"]
            if frame["complete"] is not True or set(signature) != _SIGNATURES:
                raise StoreError("Python result is missing a complete frame signature")
            expected[frame_id] = signature
        if manifest["schema_version"] == 2:
            from .workflow_api import normalized_image

            if manifest_sha256 is None:
                raise StoreError("Cohort parity requires the external manifest SHA-256")
            graph = json.loads((Path(directory) / "workflow.json").read_bytes())
            store, = [node for node in graph["nodes"] if node["type"] == "WDV3CalculationStore"]
            root = Path(store["widgets_values"][0])
            inputs = verify_cohort_inputs(root, search_frames)
            if search_digest(inputs) != manifest["search_digest"] or inputs.keys() != expected.keys():
                raise StoreError("Python coverage or external search selection differs from the export")
            for name, checksum in inputs.items():
                content = (root / name).read_bytes()
                if sha256(content) != checksum:
                    raise StoreError("Search file changed during comparison: " + name)
                with normalized_image(BytesIO(content)) as image:
                    if pixel_identity(image) != expected[name]["pixels"]:
                        raise StoreError("Python pixels differ from the search input: " + name)
        elif search_frames is not None:
            raise StoreError("Expected a cohort_final export")
        report_path = Path(report_path).resolve()
        raw_report = report_path.read_bytes()
        report = json.loads(raw_report)
        if report["schema_version"] != 1 or report["stage"] != "results":
            raise StoreError("Expected ComfyUI Export Report JSON from the results stage")
        actual = {}
        for frame in report["frames"]:
            name = frame["relative_path"]
            if name in actual:
                raise StoreError("Duplicate frame in ComfyUI report")
            actual[name] = frame_signature(frame, assets=report_path.parent)
        if not expected or actual.keys() != expected.keys():
            raise StoreError(f"Frame coverage differs: missing={sorted(expected.keys() - actual.keys())}, "
                             f"extra={sorted(actual.keys() - expected.keys())}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(schema_version=1, matched=False, issues=[dict(reason=str(exc))])
    issues = [dict(frame=name, field=field) for name in sorted(expected)
              for field in sorted(_SIGNATURES) if expected[name][field] != actual[name][field]]
    return dict(schema_version=1, matched=not issues, frames=len(expected), issues=issues,
                profile_digest=manifest["profile_digest"], previous=manifest["previous"],
                files=manifest["files"], report_sha256=sha256(raw_report))
