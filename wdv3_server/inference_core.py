"""Pod-only bridge to the persistent Python calculator. No Manager catalog."""
import csv
import hashlib
import sys
from contextlib import closing, contextmanager
from importlib import import_module
from math import isfinite
from uuid import uuid4
from weakref import ref

from manager.optimizer_contract import validate_profile
from manager.optimizer_planner import policy_options
from Scripts.inference_plan import FileDigestCache
from Scripts.optimizer_executor import CandidateExecutor, _CandidateCalculator, _runtime
from Scripts.optimizer_parity import frame_signature
from Scripts.tagger_catalog import WD_ALIASES

from .contract import require
from .manifest import Memory, estimate


def admission(entry, sizes, labels, workspace, *, device="cuda"):
    # WD can allocate a square before resizing. Only one WD image per call.
    # Charge all views (including identical/overlapping rectangles),
    # PNG/evidence copies, raw maps, filter decisions and JSON round trips.
    base = estimate(entry, progressive=True, workspace=workspace)
    area = sum(w * h for w, h in sizes)
    require(area <= 80_000_000)
    axis = max(entry.width, entry.height, *(max(pair) for pair in sizes))
    ram = base.ram + 128 * entry.pixels + 12 * axis**2
    ram += 16 * area + sum(32 * max(pair) for pair in sizes)
    ram += (len(sizes) + 1) * labels * 8192
    buffers = 12 * area
    if device == "cpu":
        require(workspace.vram == 0)
        return Memory(ram + buffers, 0)
    require(device == "cuda")
    return Memory(ram, base.vram + buffers)


def _probe_device(device):
    import torch

    require(device in ("cpu", "cuda"))
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    # Explicit allocation also catches an unusable driver. Never auto-select.
    if torch.empty(1, device=device).device.type != device:
        raise RuntimeError("unexpected inference device")


def _cpu_parameter_ranges(network):
    """Only non-overlapping, materialized FP32 parameter bytes, never storage capacity."""
    import torch

    spans = []
    try:
        for tensor in network.parameters():
            if (not isinstance(tensor, torch.nn.Parameter) or tensor.is_meta
                    or tensor.device.type != "cpu" or tensor.dtype != torch.float32
                    or not tensor.is_contiguous() or tensor.element_size() != 4):
                return ()
            start, size = tensor.data_ptr(), tensor.numel() * 4
            if type(start) is not int or start <= 0 or type(size) is not int or size <= 0:
                return ()
            spans.append((start, start + size))
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return ()
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return ()
    return tuple(spans)


class Calculator(_CandidateCalculator):
    """Split discovery from materialization even on partial geometry cache hits."""

    _pread = None
    _loading_pread = False

    def _staged_vit(self):
        wd = self.inference["wd"]
        return (wd["compute"]["device"] == "cpu" and not self.inference["sources"]
                and wd["model_id"] in ("vit", WD_ALIASES["vit"]) and "wd" not in self.hooks)

    def live_pread_bytes(self):
        if self._pread is None or self.wd is None:
            return 0
        owner, spans = self._pread
        network = owner()
        if (network is None or network is not getattr(self.wd, "model", None)
                or _cpu_parameter_ranges(network) != spans):
            self._pread = None
            return 0
        return sum(end - start for start, end in spans)

    @contextmanager
    def _forward(self, kind, path=None):
        # The shared runtime loads lazily and moves weights back to CPU before
        # returning. Inspect the actual batch at forward time, not after offload.
        if self._stage_error is not None:
            raise self._stage_error
        self._active_path = path
        self._forward_handle = None
        self._observed = False
        try:
            if "wd" not in self.hooks and self.inference["wd"]["compute"]["device"] == "cpu":
                import torch

                # Cover implicit tensor factories during lazy loads and preprocessing
                # even if the embedding process changed PyTorch's default device.
                with torch.device("cpu"):
                    yield
            else:
                yield
            if kind not in self.hooks and "wd" not in self.hooks:
                require(self._observed)
        except Exception as exc:
            # The persistent executor records failures and continues independent
            # stages. An invalid device or failed admission must stop this frame.
            self._stage_error = exc
            raise
        finally:
            if self._forward_handle is not None:
                self._forward_handle.remove()
                self._forward_handle = None

    def _emit_phase(self, phase, model=None):
        # PersistentCalculator emits inference after the staged loader returns,
        # before admission and model.to(). Never credit an injected resident.
        if phase == "load" and model == "wd" and self.wd is None:
            self._pread = None
            # The pinned load_tagger_low_ram selects explicit pread only on
            # Windows. Never infer residency from a successful mmap load.
            self._loading_pread = (sys.platform == "win32" and self._staged_vit()
                                   and self.options.get("schedule") == "staged_cpu")
        elif self._loading_pread and model == "wd" and phase == "inference":
            self._loading_pread = False
            spans = _cpu_parameter_ranges(self.wd.model)
            if spans:
                try:
                    self._pread = ref(self.wd.model), spans
                except TypeError:
                    self._pread = None
        self._admit_stage()
        super()._emit_phase(phase, model)
        # A substituted WD engine denotes a synthetic adapter run. HTTP
        # factories forbid hooks; native runs must observe every forward.
        if phase != "inference" or model in self.hooks or "wd" in self.hooks:
            return
        device = self.inference["wd"]["compute"]["device"]
        if model == "wd":
            require(self.wd.device.type == device)
            network = self.wd.model
        else:
            network = self.models[self._active_path].model

        def verify(module, inputs):
            require(inputs[0].device.type == device)
            self._observed = True

        self._forward_handle = network.register_forward_pre_hook(verify)

    def _geometry(self, action, deps):
        source = next(s for s in self.inference["sources"] if s["name"] == action["source"])
        with self._forward("yolo", source["model"]["local_path"]):
            detection = super()._geometry(action, deps)
        for i, row in enumerate(detection["regions"]):
            require(row.setdefault("region_id", i) == i)
        return detection

    def _stages(self, image):
        if self.discover:
            self.discover = False
            identity = _runtime.pixel_identity(image)
            self.images[identity] = image
            self.initial = [_runtime.Stage("wd_full", dict(pixels=identity), image_id=identity,
                                           model=self.inference["wd"])]
            for source in self.inference["sources"]:
                self.initial.append(_runtime.Stage("yolo_geometry", dict(
                    pixels=identity, geometry=_runtime.geometry_inputs(source)), image_id=identity,
                    source=source["name"], model=source["model"]))
            return self.initial, {}, []

        from Scripts.region_window import pixel_box, region_window
        from Scripts.regions import prepare_region_view
        from Scripts.sam_config import wd_config
        self._interrupt()
        sizes = []
        windows = []
        metadata = {}
        for stage, source in zip(self.initial[1:], self.inference["sources"], strict=True):
            hit = self.store.lookup(stage.key)
            rows = self.store.load(hit["artifact_id"])["payload"]["regions"]
            view = wd_config(source["rules"]["wd_view"], source["view_mode"])
            local = []
            metadata[source["name"]] = stage.key, local
            for index, row in enumerate(rows):
                require(not row.get("mask_blob") and type(row["class_id"]) is int
                        and row["class_id"] >= 0 and 0 <= row["confidence"] <= 1)
                sizes.append(region_window(row["bbox"], image.size, view)[2])
                windows.append((stage.key, local, index, row, view))
        check = self.memory_check(sizes)
        self._admit_stage = check
        check()
        self.parents = {}
        # compute_image asks for a crop report after discovery. Publish each
        # unique stage while its pixels are live, and retain only the report.
        self.completed_crops = {}
        stages = list(self.initial)
        for parent, local, index, row, view in windows:
            self._interrupt()
            check()
            geometry = dict(image_size=list(image.size), bbox=pixel_box(row["bbox"]))
            crop, meta = prepare_region_view(image, geometry, view)
            with closing(crop):
                stage = _runtime.Stage("wd_crop", dict(pixels=_runtime.pixel_identity(crop),
                    crop_policy=meta["fingerprint"] if view.edge_policy == "redistribute" else 1),
                    image_id=stages[0].image_id, model=self.inference["wd"])
                local.append((index, row, meta, stage.key))
                self.parents.setdefault(stage.key, []).append(dict(geometry=parent, region=index))
                if stage.key in self.completed_crops:
                    continue
                stages.append(stage)
                self.crops[stage.key] = crop
                try:
                    report = super()._execute_crops(_runtime.plan(self.store, [stage]), self.run_id)
                finally:
                    self.crops.clear()
                self._interrupt()
                if self._stage_error is not None:
                    raise self._stage_error
                require(report["complete"])
                self.completed_crops[stage.key], = report["actions"]
        self.inputs = {s.key: s.inputs for s in stages}
        return stages, metadata, []

    def _execute_crops(self, calculation_plan, run_id):
        require(run_id == self.run_id and all(a["status"] == "reused" for a in calculation_plan["actions"]))
        require(list(self.completed_crops) == [a["computation_key"] for a in calculation_plan["actions"]])
        return dict(schema_version=1, run_id=run_id, complete=True, actions=list(self.completed_crops.values()))

    def _wd_scores(self, images):
        policy = self.options
        try:
            if self._staged_vit():
                # Only the shared runtime's lazy loader sees this scheduling hint.
                # Filtering and exported options retain the pinned policy.
                self.options = dict(policy, schedule="staged_cpu")
            with self._forward("wd"):
                rows = super()._wd_scores(images)
        finally:
            self._loading_pread = False
            self.options = policy
        for row in rows:
            require(set(row) == set(self.categories))
            for values in row.values():
                require(all(type(v) in (float, int) and isfinite(v) and 0 <= v <= 1
                            for v in values.values()))
        return rows

    def calculate(self, store, image, memory_check):
        self.store, self.memory_check, self.discover = store, memory_check, True
        self._admit_stage = memory_check([])
        self._stage_error = None
        self._interrupt()
        try:
            self.run_id = uuid4().hex
            evidence, report = self.compute_image(image, run_id=self.run_id)
            self._interrupt()
            if self._stage_error is not None:
                raise self._stage_error
            self._admit_stage()
            require(evidence is not None and report["complete"])
        finally:
            self.images.clear()
            for crop in self.crops.values():
                crop.close()
            self.crops.clear()
            self.completed_crops = {}
            self.store = None
            self._stage_error = None
        ops = import_module(_runtime.__package__ + ".comfy_evidence")
        # Rasters stay in the per-frame scratch store. Keep all score columns.
        raw = evidence.data()
        raw["frames"][0].pop("image_png")
        evidence = type(evidence).pack("evidence", raw)
        result = ops.apply_filters(evidence, self.options).data()["frames"][0]
        stages = [{key: a[key] for key in ("stage", "computation_key", "status", "artifact_id", "source")
                   if key in a}
                  for a in report["actions"]]
        for stage in stages:
            stage["inputs"] = self.inputs[stage["computation_key"]]
            record = store.load(stage["artifact_id"])
            stage["publication"] = {key: record[key] for key in ("run_id", "generation", "publication_id")}
            if stage["stage"] == "wd_crop":
                stage["parents"] = self.parents[stage["computation_key"]]
        return dict(raw=raw, result=result, stages=stages, parity=frame_signature(result),
                    rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                    caption=ops.formatted_text(result))


def calculators(spec, settings, interrupt, hooks, resident=None):
    device = settings["device"]
    if "wd" not in hooks:
        _probe_device(device)
    worker = CandidateExecutor(None, **settings)
    cache = FileDigestCache()
    models = {}
    series = []
    for profile in spec.profiles:
        profile = validate_profile(profile)
        require(all(d["kind"] == "yolo" and d["name"].lower() in ("person", "face")
                    for d in profile["detectors"] if d["enabled"]))
        inference, categories, issues = worker._resources(profile, digest_cache=cache)
        require(not issues and categories)
        calc = Calculator(None, inference, categories=categories, options=policy_options(profile),
                          hooks=dict(hooks, interrupt=interrupt), digest_cache=cache)
        require(calc.inference["wd"].get("compute", {}).get("device") == device)
        require(all(s["model"].get("compute", {}).get("device") == device
                    for s in calc.inference["sources"]))
        require(calc.inference["wd"]["identity"]["files"]["selected_tags.csv"]
                == spec.plan.vocabulary_sha256)
        with open(inference["wd"]["files"]["selected_tags.csv"], encoding="utf-8-sig", newline="") as stream:
            labels = list(csv.DictReader(stream))
        require(len(labels) == len({row["name"] for row in labels}) == sum(map(len, categories.values())))
        for code, name in (("0", "general"), ("4", "character"), ("9", "ratings")):
            require(categories[name] == {row["name"] for row in labels if row["category"] == code})
        calc.models = models
        series.append(calc)
    if resident is not None:
        # Compatibility/limits checked before any frame uses a model;
        # resident.models/wd are shared in, loads happen lazily as before.
        resident.begin_portion(series, role=spec.plan.role, device=device)
    yield from series
