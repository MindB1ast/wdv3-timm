"""Local optimizer worker backed by the persistent calculator and tag operations."""

from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import perf_counter
from uuid import uuid4

from manager.optimizer_contract import ContractError, HEX64, digest, validate_profile
from manager.optimizer_planner import policy_options

from .artifact_store import StoreError, sha256
from .inference_plan import FileDigestCache, file_digest
from .optimizer_parity import frame_signature
from .workflow_api import normalized_image, runtime_module

_MODEL_STAGES = ("wd_full", "wd_crop", "yolo_geometry", "sam_geometry")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif"}
_INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, ImportError)
_runtime = runtime_module()


def _no_assembly_inference(*args, **kwargs):
    raise StoreError("Model execution forbidden during reuse_only assembly")


def _selection(frames):
    """Accept only the caller's authorized (relative path, file hash) projection."""
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ContractError("Search frames must be a nonempty explicit selection")
    selected = {}
    for frame in frames:
        if not isinstance(frame, dict):
            raise ContractError("Invalid search frame")
        name, checksum = frame.get("id"), frame.get("image_sha256")
        if (
            not isinstance(name, str) or "\\" in name or "\x00" in name
            or PureWindowsPath(name).drive or ":" in name
            or any(part in ("", ".", "..", ".wdv3") for part in name.split("/"))
            or PurePosixPath(name).suffix.lower() not in _IMAGE_SUFFIXES
            or name in selected or not isinstance(checksum, str) or not HEX64.fullmatch(checksum)
        ):
            raise ContractError("Invalid or duplicate search image identity")
        selected[name] = checksum
    return selected


def _issue(reason, *, source=None, stage=None, detail=None):
    return dict(reason=reason, source=source, stage=stage, detail=detail)


def _action_issues(actions):
    return [_issue(row["reason"], source=row.get("source"), stage=row["stage"],
                   detail=row.get("detail"))
            for row in actions if row["status"] not in ("reused", "computed")]


def _check_scores(scores, categories):
    if any(not isinstance(scores.get(category), dict) or set(scores[category]) != names
           for category, names in categories.items()):
        raise StoreError("Incomplete WD raw scores: dictionary does not match local selected_tags.csv")


def _check_sam_masks(payload):
    if any(not region.get("mask_blob") for region in payload["regions"]):
        raise StoreError("SAM geometry is missing a source mask")


def _preflight_wd(profile, directory, device, digest_cache=None):
    from .tagger_catalog import resolve_model_id
    from .tagger_preprocessing import transform_metadata
    from .tagger_resources import load_tagger_metadata

    model_id = resolve_model_id(profile["model"])
    labels, transform, directory = load_tagger_metadata(
        model_id, directory.parent, local_path=directory, allow_download=False)
    metadata = transform_metadata(transform)
    if any(metadata.get(key) != value for key, value in profile["preprocess"].items()):
        raise StoreError("WD preprocessing does not match the profile")
    weights = next(directory / name for name in ("model.safetensors", "pytorch_model.bin")
                   if (directory / name).is_file())
    files = {"weights": weights}
    for name in ("config.json", "selected_tags.csv", "preprocess.json", "tagger-source.json"):
        if (directory / name).is_file():
            files[name] = directory / name
    for key, path in (("weights_sha256", weights), ("labels_sha256", files["selected_tags.csv"])):
        if profile[key] and (digest_cache.digest(path) if digest_cache is not None
                             else file_digest(path)) != profile[key]:
            raise StoreError(f"WD {key} does not match the profile")
    spec = dict(model_id=model_id, local_path=str(directory), compute={"device": device},
                profile=metadata, files={key: str(path) for key, path in files.items()})
    categories = {
        "general": {labels.names[index] for index in labels.general},
        "character": {labels.names[index] for index in labels.character},
        "ratings": {labels.names[index] for index in labels.rating},
    }
    return spec, categories


class _FrameStoreProxy:
    """Frame-local delegating view over the caller's artifact store.

    Used only by the calculators and integrity checks of one series
    assembly frame. The wrapped store object is never mutated (not even
    temporarily, so an interruption before any try block cannot leave a
    patched method behind): load() memoises immutable artifact records
    by artifact_id in this proxy's own cache and returns a deepcopy, so
    neither the caller's store nor other frames/consumers observe cached
    objects. Every other attribute and method -- including the
    integrity-verifying lookup and artifact saving -- delegates to the
    wrapped store unchanged.
    """

    def __init__(self, store):
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_cache", {})

    def load(self, artifact_id, *args, **kwargs):
        if args or kwargs:
            return self._store.load(artifact_id, *args, **kwargs)
        cache = self._cache
        if artifact_id not in cache:
            cache[artifact_id] = self._store.load(artifact_id)
        return deepcopy(cache[artifact_id])

    def clear(self):
        self._cache.clear()

    def __getattr__(self, name):
        if name == "_store":
            raise AttributeError(name)
        return getattr(self._store, name)

    def __setattr__(self, name, value):
        # Never forward writes to the wrapped store: attributes set on
        # the proxy stay on the proxy.
        object.__setattr__(self, name, value)


class _CandidateCalculator(_runtime.PersistentCalculator):
    def __init__(self, store, inference, *, categories, options, hooks, digest_cache=None,
                 identity_anchor=None, shared_stages=None):
        super().__init__(store, inference, options=options, hooks=hooks,
                         digest_cache=digest_cache, identity_anchor=identity_anchor)
        self.categories = categories
        self.geometry_attempts = {}
        # Optional per-frame cache shared between the calculators of one
        # series assembly frame (see _run_series). None on the single path.
        self._shared_stages = shared_stages

    def _stages_key(self, image):
        """Key of the stage inputs _stages actually consumes.

        _stages reads the WD spec, each source's geometry inputs (which
        exclude all rules), its model spec, view fields and only the
        rules' wd_view. Other detector rules (only_from_source, region
        thresholds, tag rules) never reach _stages: they live in the
        evidence source_settings built during packaging, which stays
        per variant. Any doubt returns None and disables sharing.
        """
        try:
            sources = []
            for source in self.inference["sources"]:
                sources.append({
                    "name": source.get("name"), "kind": source.get("kind"),
                    "model": source.get("model"),
                    "geometry": _runtime.geometry_inputs(source),
                    "view_mode": source.get("view_mode"),
                    "padding_unit": source.get("padding_unit"),
                    "padding_px": source.get("padding_px"),
                    "background_rgb": source.get("background_rgb"),
                    "wd_view": (source.get("rules") or {}).get("wd_view"),
                })
            return (id(image), digest({"wd": self.inference["wd"],
                                        "sources": sources}))
        except Exception:
            return None

    def _stages(self, image):
        cache = self._shared_stages
        if cache is None:
            return super()._stages(image)
        key = self._stages_key(image)
        if key is None:
            return super()._stages(image)
        hit = cache.get(key)
        if hit is None:
            result = super()._stages(image)
            stages, metadata, pending = result
            identity = stages[0].image_id if stages else None
            cache[key] = (deepcopy(stages), deepcopy(metadata),
                          deepcopy(pending), dict(self.crops), identity)
            return result
        stages, metadata, pending, crops, identity = hit
        if identity is not None:
            self.images[identity] = image
        self.crops.update(crops)
        return deepcopy(stages), deepcopy(metadata), deepcopy(pending)

    def _geometry(self, action, deps):
        name = action["source"]
        self.geometry_attempts[name] = self.geometry_attempts.get(name, 0) + 1
        result = super()._geometry(action, deps)
        if action["stage"] == "sam_geometry":
            _check_sam_masks(result.get("payload", result))
        return result

    def _wd_scores(self, images):
        rows = super()._wd_scores(images)
        if len(rows) != len(images):
            raise StoreError("WD returned wrong batch length")
        for row in rows:
            _check_scores(row, self.categories)
        return rows


class CandidateExecutor:
    """Operate only on the supplied artifact store and an explicit search selection.

    Model bindings and optional test hooks are trusted worker configuration, not
    profile or agent arguments. No attempt is made to download weights.
    """

    def __init__(self, store, *, wd_models, yolo_models=None, sam_models=None, device="cpu", hooks=None,
                 schedule="frame", low_memory_mode=True, reserve_mib=768,
                 tree_limit_mib=4608, poll_seconds=0.25, remote_snapshot=None):
        from .low_ram_mode import normalize_limits, normalize_schedule
        self.store = store
        self.wd_models = dict(wd_models)
        self.yolo_models = dict(yolo_models or {})
        self.sam_models = dict(sam_models or {})
        self.device = device
        self.hooks = hooks
        self.schedule = normalize_schedule(schedule, low_memory_mode)
        self.low_memory_mode = low_memory_mode
        if self.schedule == "staged_cpu" and device != "cpu":
            raise ContractError("schedule=staged_cpu requires device='cpu'")
        self.limits = normalize_limits(reserve_mib, tree_limit_mib, poll_seconds)
        self.remote_snapshot = remote_snapshot
        self._calculations = store
        if remote_snapshot is not None:
            from .remote_snapshot import ReplayStore, snapshot
            if self.device != "cpu" or self.schedule != "frame":
                raise ContractError("Snapshot requires local cpu/frame filtering")
            self._producer = snapshot(store, remote_snapshot, verify=True)
            self._calculations = ReplayStore(store, self._producer)
            self._local_pin = self._replay_versions()
            if self._producer["schema"] == "verified-search-v1":
                from .remote_snapshot import campaign_versions
                if campaign_versions(self._local_pin) != self._producer["versions"][1]:
                    raise StoreError("Changed campaign worker")

    def _replay_versions(self):
        from .optimizer_versions import observed_versions
        from .remote_snapshot import bound_versions
        local = observed_versions(dict(wd_models=self.wd_models, yolo_models=self.yolo_models,
                                       sam_models=self.sam_models, device=self.device))
        return bound_versions(local, self.remote_snapshot, Path(__file__).resolve().parents[1])

    def _check_replay(self, frames, mode, refresh=()):
        if self.remote_snapshot is None:
            return
        from .remote_snapshot import snapshot
        if mode != "reuse_only" or refresh:
            raise ContractError("Producer snapshot is restricted to reuse_only")
        if (not set(_selection(frames).values()) <= set(self._producer["frames"])
                or snapshot(self.store, self.remote_snapshot) != self._producer
                or self._replay_versions() != self._local_pin):
            raise StoreError("Stale local filter or producer snapshot")

    def _lookup_spec(self, inference, anchor):
        if self.remote_snapshot is None:
            return inference
        from .remote_snapshot import producer_inference
        return producer_inference(inference, anchor, self._producer["producer"])

    def _source(self, detector, digest_cache=None):
        source = {key: detector[key] for key in ("name", "kind", "confidence", "rules")}
        if detector["kind"] == "sam":
            return self._sam_source(source, detector)
        path = Path(self.yolo_models[detector["model_path"]]).resolve(strict=True)
        if not path.is_file() or path.suffix.lower() not in (".pt", ".pth"):
            raise StoreError("Expected a local YOLO weights file")
        current = digest_cache.digest(path) if digest_cache is not None else file_digest(path)
        if detector["model_sha256"] and current != detector["model_sha256"]:
            raise StoreError("YOLO weights do not match the profile")
        source["rules"] = dict(source["rules"], wd_view=dict(schema_version=1, **detector["wd_view"]))
        return dict(source, classes=detector["classes"], model=dict(
            local_path=str(path), files={"weights": str(path)}, adapter="legacy-yolo-v1",
            compute={"device": self.device}))

    def _sam_source(self, source, detector):
        path = Path(self.sam_models[detector["name"]]).resolve(strict=True)
        processing = import_module(_runtime.__package__ + ".comfy_processing")
        from .sam_transformers import METADATA_FILES

        folder = processing.sam_folder(str(path), str(path), allow_download=False)
        files = {name: str(folder / name) for name in METADATA_FILES if (folder / name).is_file()}
        files["weights"] = str(folder / "model.safetensors")
        settings = dict(checkpoint=str(folder), device=self.device, model_id="unsloth/sam3.1",
                        backend="transformers", allow_download=False)
        view = detector["view"]
        padding = view["padding_value"]
        if view["edge_policy"] == "redistribute":
            source["rules"] = dict(source["rules"], wd_view={
                "schema_version": 1, **{key: value for key, value in view.items() if key != "mode"},
            })
            padding = 0
        source.update({key: detector[key] for key in
                       ("prompt", "mask_threshold", "min_mask_area_px", "max_regions")})
        return dict(source, view_mode=view["mode"], padding_unit=view["padding_unit"]
                    if view["edge_policy"] == "clip" else "px",
                    padding_px=int(padding) if float(padding).is_integer() else padding,
                    background_rgb=view["background_rgb"], model=dict(
                        files=files, settings=settings, adapter="legacy-sam-v1",
                        compute={"device": self.device}))

    def _resources(self, profile, digest_cache=None):
        issues, sources = [], []
        wd, categories = None, None
        try:
            path = Path(self.wd_models[profile["tagger"]["model"]]).resolve(strict=True)
            wd, categories = _preflight_wd(profile["tagger"], path, self.device,
                                           digest_cache=digest_cache)
        except _INPUT_ERRORS as exc:
            issues.append(_issue("model_unavailable", source="full", stage="wd_full", detail=str(exc)))
        for detector in profile["detectors"]:
            if not detector["enabled"]:
                continue
            try:
                sources.append(self._source(detector, digest_cache=digest_cache))
            except _INPUT_ERRORS as exc:
                issues.append(_issue("source_unavailable", source=detector["name"],
                                     stage=detector["kind"] + "_geometry", detail=str(exc)))
        return dict(schema_version=1, wd=wd, sources=sources), categories, issues

    def inference_settings(self, profile):
        """Compile a local ComfyUI preset with the same model spec as the worker."""
        profile = validate_profile(profile)
        inference, _, issues = self._resources(profile)
        if issues:
            raise StoreError(str(issues))
        return _runtime.normalize_inference(inference)

    @contextmanager
    def _image(self, name, checksum):
        path = self.store.resolve_dataset_path(name)
        if (path.relative_to(self.store.dataset_root).as_posix() != name
                or path.is_relative_to(self.store.root)):
            raise StoreError("Search image must be an exact dataset path outside the artifact store")
        content = path.read_bytes()
        if sha256(content) != checksum:
            raise StoreError("Search image no longer matches the snapshot")
        with normalized_image(BytesIO(content)) as image:
            yield image

    def _check_cached(self, entry, categories, store=None):
        # store defaults to the executor's own store (single path); the
        # series assembly passes its frame-local proxy instead.
        store = self.store if store is None else store
        for action in entry["actions"]:
            if action["status"] != "reused":
                continue
            raw = store.load(action["artifact_id"])["payload"]
            if action["stage"] in ("wd_full", "wd_crop"):
                _check_scores(raw, categories)
            elif action["stage"] == "sam_geometry":
                _check_sam_masks(raw)

    def _attempt(self, calculator, image, mode, run_id, result, costs):
        started = perf_counter()
        try:
            evidence, report = calculator.compute_image(image, mode=mode, run_id=run_id)
        finally:
            costs["calculation_seconds"] += perf_counter() - started
        result["actions"] = report["actions"]
        if evidence is None:
            return _action_issues(report["actions"]) or [_issue("evidence_incomplete")]
        started = perf_counter()
        try:
            operations = import_module(_runtime.__package__ + ".comfy_evidence")
            filtered = operations.apply_filters(evidence, calculator.options).data()["frames"][0]
            result.update(evidence_ref=report["evidence_ref"], model=filtered["model"],
                          merged_tags=filtered["merged_tags"], geometry=filtered["geometry"],
                          parity=frame_signature(filtered),
                          regions={source: [{k: v for k, v in row.items() if k not in
                                             ("raw_scores", "mask_png", "decisions")} for row in rows]
                                   for source, rows in filtered["detectors"].items()})
        finally:
            costs["filter_seconds"] += perf_counter() - started
        return []

    @staticmethod
    def _series_key(calculator):
        """Compatibility key of a series variant inside one frame.

        Built from the calculator's normalised inference (model/source
        identities, source rules and settings embedded in the evidence
        package) and its identity anchor. Filter-only policy options
        (thresholds, only_from_source handled through source settings,
        tag rules) are not part of the inference: thresholds live in
        calculator.options and are applied per variant after sharing,
        while source rules/settings already differ in the inference.
        """
        return digest({"inference": calculator.inference,
                       "anchor": calculator.identity_anchor})

    def _series_filter(self, calculator, evidence, evidence_ref, result, costs):
        """Apply one variant's filters to its own copy of shared evidence."""
        started = perf_counter()
        try:
            operations = import_module(_runtime.__package__ + ".comfy_evidence")
            filtered = operations.apply_filters(
                deepcopy(evidence), calculator.options).data()["frames"][0]
            result.update(evidence_ref=evidence_ref, model=filtered["model"],
                          merged_tags=filtered["merged_tags"], geometry=filtered["geometry"],
                          parity=frame_signature(filtered),
                          regions={source: [{k: v for k, v in row.items() if k not in
                                             ("raw_scores", "mask_png", "decisions")} for row in rows]
                                   for source, rows in filtered["detectors"].items()})
        finally:
            costs["filter_seconds"] += perf_counter() - started
        return []

    def _process(self, profile, frames, mode, run_id, *, execute):
        self._check_replay(frames, mode)
        started = perf_counter()
        profile = validate_profile(profile)
        selected = _selection(frames)
        if mode not in ("reuse", "reuse_only"):
            raise ContractError("Optimizer mode must be reuse or reuse_only")
        if any(detector["name"] == "full" for detector in profile["detectors"]):
            raise ContractError("Source name 'full' is reserved")
        plan = dict(profile_digest=digest(profile), mode=mode, frames=[], issues=[],
                    estimated_calls={stage: 0 for stage in _MODEL_STAGES}, deferred_regions=0)
        result = dict(schema_version=1, run_id=run_id, plan=plan, frames={})
        costs = dict(calculation_seconds=0.0, filter_seconds=0.0, model_calls={}, geometry_attempts={})
        calculator = None
        try:
            inference, categories, issues = self._resources(profile)
            plan["issues"] = issues
            if not issues:
                if self.remote_snapshot is not None:
                    inference = self._lookup_spec(inference, self._series_anchor(profile, inference, None))
                calculator = _CandidateCalculator(
                    self._calculations, inference, categories=categories,
                    options=dict(policy_options(profile), schedule=self.schedule,
                                 low_memory_mode=self.low_memory_mode),
                    hooks=self.hooks)
                for name, checksum in selected.items():
                    planned = dict(id=name, actions=[], pending_regions=[], ready=False, issues=[])
                    row = dict(complete=False)
                    plan["frames"].append(planned)
                    try:
                        with self._image(name, checksum) as image:
                            planned.update(calculator.plan_image(image, mode=mode))
                            self._check_cached(planned, categories, self._calculations)
                            if execute and (mode != "reuse_only" or planned["ready"]):
                                row["issues"] = self._attempt(calculator, image, mode, run_id, row, costs)
                    except _INPUT_ERRORS as exc:
                        row["issues"] = [_issue("evidence_or_input_invalid", detail=str(exc))]
                        if "actions" not in row:
                            planned.update(ready=False, issues=row["issues"])
                    finally:
                        for crop in calculator.crops.values():
                            crop.close()
                        calculator.crops.clear()
                        calculator.images.clear()
                    missing = _action_issues(planned["actions"] + planned["pending_regions"])
                    if mode == "reuse":
                        for action in planned["actions"]:
                            if action["status"] != "reused":
                                plan["estimated_calls"][action["stage"]] += 1
                    plan["deferred_regions"] += len(planned["pending_regions"])
                    if execute:
                        row.setdefault("issues", missing)
                        row["complete"] = not row["issues"] and "evidence_ref" in row
                        result["frames"][name] = row
        finally:
            if calculator is not None:
                costs["model_calls"] = dict(calculator.counters)
                costs["geometry_attempts"] = dict(calculator.geometry_attempts)
                calculator.close()
        self._check_replay(frames, mode)
        plan["ready"] = not plan["issues"] and all(row["ready"] for row in plan["frames"])
        if not execute:
            return plan
        result["issues"] = plan["issues"] + [dict(issue, frame=name)
                                              for name, row in result["frames"].items()
                                              for issue in row["issues"]]
        result["complete"] = not result["issues"] and len(result["frames"]) == len(selected)
        costs["total_seconds"] = perf_counter() - started
        result["costs"] = costs
        return result

    def plan(self, profile, frames, *, mode="reuse"):
        """Check reuse with no model loading or inference; unknown crops are deferred."""
        return self._process(profile, frames, mode, None, execute=False)

    def run(self, profile, frames, *, mode="reuse", run_id=None):
        """Return one candidate's plan, frame results, costs and incomplete reasons."""
        return self._process(profile, frames, mode, run_id or uuid4().hex, execute=True)

    def _series_inputs(self, profiles, digest_cache=None):
        if not isinstance(profiles, dict) or not profiles:
            raise ContractError("Series profiles must be a nonempty mapping")
        variants, metadata = [], {}
        for name, profile in profiles.items():
            if not isinstance(name, str) or not name:
                raise ContractError("Profile variant names must be nonempty text")
            validated = validate_profile(profile)
            if any(detector["name"] == "full" for detector in validated["detectors"]):
                raise ContractError("Source name 'full' is reserved")
            inference, categories, issues = self._resources(validated, digest_cache=digest_cache)
            anchor = None
            if not issues:
                anchor = self._series_anchor(validated, inference, digest_cache)
                inference = self._lookup_spec(inference, anchor)
            metadata[name] = dict(profile=validated, inference=inference,
                                  categories=categories, issues=issues, anchor=anchor)
            if not issues:
                variants.append(dict(name=name, inference=inference,
                                     options=policy_options(validated)))
        return variants, metadata

    def _series_anchor(self, profile, inference, digest_cache):
        """Verify resource files against the profile hashes right after preflight.

        The anchor pins the identity verified at series start; mid-series
        verification compares against it even when the spec is pinned. A file
        swapped between the preflight read and this snapshot is refused here
        with the explicit expected/current hashes from the profile.
        """
        anchor = _runtime.identity_anchor(inference, digest_cache)
        tagger = profile["tagger"]
        wd_identity = anchor["wd"]
        if wd_identity is not None:
            # Raw file SHA semantics, exactly as _preflight_wd verified them:
            # weights_sha256 = file_digest(weights), labels_sha256 =
            # file_digest(selected_tags.csv); the identity dict's combined
            # weights_sha256 is never compared to profile pins.
            expected = tagger.get("weights_sha256")
            current = (wd_identity.get("files") or {}).get("weights")
            if expected and current != expected:
                raise StoreError(f"WD weights_sha256 changed within the series call: "
                                 f"expected {expected}, current {current}")
            expected = tagger.get("labels_sha256")
            current = (wd_identity.get("files") or {}).get("selected_tags.csv")
            if expected and current != expected:
                raise StoreError(f"WD labels_sha256 changed within the series call: "
                                 f"expected {expected}, current {current}")
        enabled = [d for d in profile["detectors"] if d["enabled"]]
        for detector, identity in zip(enabled, anchor["sources"]):
            expected = detector.get("model_sha256")
            current = ((identity or {}).get("files") or {}).get("weights")
            if expected and current != expected:
                raise StoreError(f"YOLO model_sha256 changed within the series call for "
                                 f"{detector['name']}: expected {expected}, current {current}")
        return anchor

    def _series_frames(self, frames):
        selected = _selection(frames)
        return [dict(id=name, relative_path=name, image_sha256=checksum)
                for name, checksum in selected.items()]

    def _series_opener(self):
        return lambda frame: self._image(frame["id"], frame["image_sha256"])

    @staticmethod
    def _low_ram_options(low_ram):
        if low_ram is None:
            return {}
        if not isinstance(low_ram, dict):
            raise ContractError("low_ram must be an object")
        allowed = {"limits", "python", "worker_module", "cwd", "env", "timeout",
                   "cancel", "monitor_factory", "temp_root", "group_runner"}
        unknown = sorted(set(low_ram) - allowed)
        if unknown:
            raise ContractError("Unknown low_ram fields: " + ", ".join(unknown))
        # Internal-only seam: a callable group_runner may only be supplied
        # in-process by trusted callers (never via JSON/config, which
        # cannot carry callables). SeriesRunner already supports it.
        if "group_runner" in low_ram and not callable(low_ram["group_runner"]):
            raise ContractError("low_ram group_runner must be callable")
        return dict(low_ram)

    def _series_profile_plan(self, name, meta, frame_rows, raw):
        issues = list(meta["issues"])
        actions = [a for a in raw["actions"]
                   if any(row.get("variant") == name for row in a.get("consumers", []))]
        deferred = [row for row in raw["deferred"]
                    if name in row.get("variants", [])]
        ready = (not issues and not deferred
                 and all(a["status"] in ("reused", "skipped") for a in actions))
        estimated = {stage: 0 for stage in _MODEL_STAGES}
        for action in actions:
            if action["status"] in ("missing", "invalidated"):
                estimated[action["stage"]] = estimated.get(action["stage"], 0) + 1
        return dict(profile_digest=digest(meta["profile"]), mode=raw["mode"],
                    frames=[], issues=issues, estimated_calls=estimated,
                    deferred_regions=len(deferred), ready=ready), actions

    def plan_series(self, profiles, frames, *, mode="reuse", refresh=(), low_ram=None):
        """Plan all authorized frames and admitted variants without model calls."""
        if mode not in ("reuse", "reuse_only", "refresh"):
            raise ContractError("Series mode must be reuse, reuse_only or refresh")
        self._check_replay(frames, mode, refresh)
        digest_cache = FileDigestCache()
        try:
            result = self._plan_series(profiles, frames, mode, refresh, low_ram, digest_cache)
            self._check_replay(frames, mode, refresh)
            return result
        finally:
            digest_cache.close()

    def _plan_series(self, profiles, frames, mode, refresh, low_ram, digest_cache):
        low_ram_options = self._low_ram_options(low_ram)
        if self.schedule == "staged_cpu":
            low_ram_options.setdefault("limits", self.limits)
        frame_rows = self._series_frames(frames)
        variants, metadata = self._series_inputs(profiles, digest_cache=digest_cache)
        issues = [dict(issue, variant=name) for name, meta in metadata.items()
                  for issue in meta["issues"]]
        if not variants:
            return dict(schema_version=1, mode=mode, refresh=list(refresh),
                        frames=frame_rows, variants=[], actions=[], groups=[],
                        reused=[], missing=[], skipped=[], deferred=[], shared=[],
                        estimated_calls={stage: 0 for stage in _MODEL_STAGES},
                        ready=False, issues=issues, deferred_regions=0, profiles={})
        runner = _runtime.SeriesRunner(self._calculations, variants,
                                       open_frame=self._series_opener(), hooks=None,
                                       options={"schedule": self.schedule},
                                       digest_cache=digest_cache,
                                       identity_anchors={name: meta["anchor"]
                                                         for name, meta in metadata.items()
                                                          if self.remote_snapshot is None and meta["anchor"] is not None},
                                       **low_ram_options)
        raw = runner.plan(frame_rows, mode=mode, refresh=refresh)
        raw["issues"] = issues
        raw["deferred_regions"] = len(raw.get("deferred", []))
        raw["profiles"] = {}
        for name, meta in metadata.items():
            profile_plan, _ = self._series_profile_plan(name, meta, frame_rows, raw)
            raw["profiles"][name] = dict(ready=profile_plan["ready"],
                                         issues=profile_plan["issues"],
                                         estimated_calls=profile_plan["estimated_calls"],
                                         deferred_regions=profile_plan["deferred_regions"])
        raw["ready"] = raw["ready"] and not issues
        return raw

    def run_series(self, profiles, frames, *, mode="reuse", refresh=(), run_id=None,
                   low_ram=None):
        """Run variants through one shared streaming plan and reassemble via reuse_only."""
        if mode not in ("reuse", "reuse_only", "refresh"):
            raise ContractError("Series mode must be reuse, reuse_only or refresh")
        self._check_replay(frames, mode, refresh)
        digest_cache = FileDigestCache()
        try:
            result = self._run_series(profiles, frames, mode, refresh, run_id, low_ram, digest_cache)
            self._check_replay(frames, mode, refresh)
            return result
        finally:
            digest_cache.close()

    def _run_series(self, profiles, frames, mode, refresh, run_id, low_ram, digest_cache):
        low_ram_options = self._low_ram_options(low_ram)
        if self.schedule == "staged_cpu":
            low_ram_options.setdefault("limits", self.limits)
        profile_order = list(profiles) if isinstance(profiles, dict) else []
        frame_rows = self._series_frames(frames)
        variants, metadata = self._series_inputs(profiles, digest_cache=digest_cache)
        run_id = run_id or uuid4().hex
        if variants:
            runner = _runtime.SeriesRunner(self._calculations, variants,
                                           open_frame=self._series_opener(),
                                           hooks=self.hooks, options={"schedule": self.schedule},
                                           digest_cache=digest_cache,
                                           identity_anchors={name: meta["anchor"]
                                                             for name, meta in metadata.items()
                                                              if self.remote_snapshot is None and meta["anchor"] is not None},
                                           **low_ram_options)
            raw = runner.run(frame_rows, mode=mode, refresh=refresh, run_id=run_id,
                             assemble=False)
        else:
            raw = dict(schema_version=1, mode=mode, run_id=run_id,
                       plan=dict(schema_version=1, mode=mode, actions=[], groups=[],
                                 ready=False, frames=frame_rows, variants=[],
                                 reused=[], missing=[], skipped=[], deferred=[],
                                 shared=[], estimated_calls={stage: 0 for stage in _MODEL_STAGES}),
                       groups=[], counters={}, geometry_attempts={}, issues=[],
                       complete=False)
        raw_issues = [dict(issue) for issue in raw.get("issues", [])]
        raw_issues.extend(dict(issue, variant=name) for name, meta in metadata.items()
                          for issue in meta["issues"])
        series = dict(schema_version=1, run_id=run_id, mode=mode, plan=raw["plan"],
                      groups=list(raw.get("groups", [])), complete=raw["complete"],
                      issues=raw_issues, results={},
                      costs=dict(calculation_seconds=0.0, filter_seconds=0.0,
                                 model_calls=dict(raw.get("counters") or {}),
                                 geometry_attempts=dict(raw.get("geometry_attempts") or {}),
                                 total_seconds=0.0))
        started = perf_counter()
        prepared = []
        for name in profile_order:
            meta = metadata.get(name)
            if meta is None:
                continue
            profile_plan, _ = self._series_profile_plan(name, meta, frame_rows, raw["plan"])
            result = dict(schema_version=1, run_id=run_id, plan=profile_plan,
                          frames={}, issues=[],
                          costs=dict(calculation_seconds=0.0, filter_seconds=0.0,
                                     model_calls={}, geometry_attempts={}))
            series["results"][name] = result
            if meta["issues"]:
                result["issues"] = list(meta["issues"])
                result["complete"] = False
                result["costs"]["model_calls"] = {key: 0 for key in (
                    "wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference")}
                profile_plan["issues"] = list(meta["issues"])
                series["complete"] = False
                prepared.append(dict(name=name, meta=meta, result=result,
                                     profile_plan=profile_plan, active=False))
                continue
            result["costs"]["model_calls"] = dict.fromkeys(
                ("wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"), 0)
            prepared.append(dict(name=name, meta=meta, result=result,
                                 profile_plan=profile_plan, active=True))
        active = [entry for entry in prepared if entry["active"]]
        assembly_hooks = dict(self.hooks or {})
        for kind in ("wd", "yolo", "sam"):
            assembly_hooks.setdefault(kind, _no_assembly_inference)
        for frame in frame_rows:
            if not active:
                break
            frame_id = frame["id"]
            rows, planned_by_name, calculators, groups = {}, {}, {}, {}
            shared_stages = {}
            # Frame-local proxy: the caller's store is never mutated.
            frame_store = _FrameStoreProxy(self._calculations)
            for entry in active:
                planned = dict(id=frame_id, actions=[], pending_regions=[], ready=False,
                               issues=[])
                planned_by_name[entry["name"]] = planned
                rows[entry["name"]] = dict(complete=False)
                entry["profile_plan"]["frames"].append(planned)
            try:
                with self._image(frame_id, frame["image_sha256"]) as image:
                    for entry in active:
                        name, meta = entry["name"], entry["meta"]
                        planned, row = planned_by_name[name], rows[name]
                        calculator = None
                        try:
                            calculator = _CandidateCalculator(
                                frame_store, meta["inference"], categories=meta["categories"],
                                options=policy_options(meta["profile"]), hooks=assembly_hooks,
                                digest_cache=digest_cache,
                                identity_anchor=meta["anchor"] if self.remote_snapshot is None else None,
                                shared_stages=shared_stages)
                            calculators[name] = calculator
                            key = self._series_key(calculator)
                            group = groups.get(key)
                            if group is None:
                                group = dict(
                                    leader=calculator, leader_entry=entry,
                                    planned=calculator.plan_image(image, mode="reuse_only"),
                                    done=False, evidence=None, report=None,
                                    error_detail=None)
                                groups[key] = group
                            planned.update(deepcopy(group["planned"]))
                            self._check_cached(planned, meta["categories"], store=frame_store)
                            if planned["ready"]:
                                if not group["done"]:
                                    compute_started = perf_counter()
                                    try:
                                        group["evidence"], group["report"] = \
                                            group["leader"].compute_image(
                                                image, mode="reuse_only", run_id=run_id)
                                    except _INPUT_ERRORS as exc:
                                        # Memoise the controlled group failure:
                                        # later members get the same diagnostic
                                        # without repeating the failed compute.
                                        group["error_detail"] = str(exc)
                                        group["done"] = True
                                        raise
                                    finally:
                                        leader_costs = group["leader_entry"]["result"]["costs"]
                                        leader_costs["calculation_seconds"] += \
                                            perf_counter() - compute_started
                                    group["done"] = True
                                if group["error_detail"] is not None:
                                    row["issues"] = [_issue(
                                        "evidence_or_input_invalid",
                                        detail=group["error_detail"])]
                                    planned.update(ready=False, issues=row["issues"])
                                else:
                                    report = group["report"]
                                    row["actions"] = deepcopy(report["actions"])
                                    if group["evidence"] is None:
                                        row["issues"] = (_action_issues(report["actions"])
                                                         or [_issue("evidence_incomplete")])
                                    else:
                                        row["issues"] = self._series_filter(
                                            calculator, group["evidence"],
                                            report["evidence_ref"], row,
                                            entry["result"]["costs"])
                            else:
                                row["issues"] = (_action_issues(
                                    planned["actions"] + planned["pending_regions"])
                                    or [_issue("evidence_incomplete")])
                        except _INPUT_ERRORS as exc:
                            row["issues"] = [_issue("evidence_or_input_invalid", detail=str(exc))]
                            if "actions" not in row:
                                planned.update(ready=False, issues=row["issues"])
            except _INPUT_ERRORS as exc:
                for entry in active:
                    name = entry["name"]
                    if "issues" not in rows[name]:
                        rows[name]["issues"] = [_issue(
                            "evidence_or_input_invalid", detail=str(exc))]
                        planned_by_name[name].update(
                            ready=False, issues=rows[name]["issues"])
            finally:
                for name, calculator in calculators.items():
                    # A shared compute runs only on its leader. Count each actual
                    # calculator once, not the report copied to every group member.
                    variant = series["results"][name]["costs"]["model_calls"]
                    total = series["costs"]["model_calls"]
                    for operation, count in calculator.counters.items():
                        variant[operation] = variant.get(operation, 0) + count
                        total[operation] = total.get(operation, 0) + count
                    for crop in calculator.crops.values():
                        crop.close()
                    calculator.crops.clear()
                    calculator.images.clear()
                    calculator.close()
                # Drop every per-frame heavy reference (group evidence,
                # shared crops/metadata, memoised payloads) here, including
                # on errors, so nothing from this frame is retained into
                # the next frame or via this function's locals/traceback.
                calculator = None
                calculators.clear()
                groups.clear()
                shared_stages.clear()
                frame_store.clear()
            for entry in active:
                name = entry["name"]
                planned, row = planned_by_name[name], rows[name]
                missing = _action_issues(planned["actions"] + planned["pending_regions"])
                row.setdefault("issues", missing)
                row["complete"] = not row["issues"] and "evidence_ref" in row
                entry["result"]["frames"][frame_id] = row
        for entry in active:
            name, meta, result = entry["name"], entry["meta"], entry["result"]
            costs = result["costs"]
            if any(costs["model_calls"].values()):
                meta["issues"].append(_issue("unexpected_assembly_inference"))
                series["issues"].append(dict(_issue("unexpected_assembly_inference"), variant=name))
            result["issues"] = [dict(issue, frame=name_) for name_, row_ in result["frames"].items()
                                for issue in row_["issues"]] + list(meta["issues"])
            result["complete"] = (not result["issues"]
                                  and len(result["frames"]) == len(frame_rows)
                                  and all(row["complete"] for row in result["frames"].values()))
            entry["profile_plan"]["ready"] = result["complete"]
            series["costs"]["calculation_seconds"] += costs["calculation_seconds"]
            series["costs"]["filter_seconds"] += costs["filter_seconds"]
            if not result["complete"]:
                series["complete"] = False
        series["costs"]["total_seconds"] = perf_counter() - started
        if mode == "reuse_only" and any(series["costs"]["model_calls"].values()):
            series["complete"] = False
            series["issues"].append(_issue("unexpected_replay_inference"))
        return series

    def run_staged(self, profile, frames, *, mode="reuse", refresh=(), run_id=None):
        """Run one candidate through the isolated staged series path.

        Returns a run()-compatible report for the candidate: frames, issues,
        complete and costs with the shared series model work counted once.
        """
        if self.schedule != "staged_cpu":
            raise ContractError("schedule is not staged_cpu")
        name = "candidate"
        series = self.run_series({name: profile}, frames, mode=mode, refresh=refresh, run_id=run_id)
        variant = (series.get("results") or {}).get(name)
        if variant is None:
            raise ContractError("staged series did not produce the candidate result")
        series_issues = list(series.get("issues", []))
        variant_issues = list(variant.get("issues", []))
        issues = series_issues + [issue for issue in variant_issues if issue not in series_issues]
        series_costs = series.get("costs", {})
        variant_costs = variant.get("costs", {})
        costs = dict(variant_costs)
        costs.update({key: series_costs.get(key, {})
                      for key in ("model_calls", "geometry_attempts")})
        costs["total_seconds"] = series_costs.get("total_seconds", variant_costs.get("total_seconds", 0.0))
        return dict(
            schema_version=1,
            run_id=series.get("run_id", run_id),
            mode=mode,
            schedule="staged_cpu",
            complete=bool(series.get("complete") and variant.get("complete")),
            issues=issues,
            plan=variant.get("plan", {}),
            frames=variant.get("frames", {}),
            costs=costs,
            series=dict(plan=series.get("plan", {}), groups=series.get("groups", []),
                        costs=series_costs),
        )
