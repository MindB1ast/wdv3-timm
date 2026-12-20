"""One fixed tag/search plan per server. No inference imports during HTTP setup."""
import hashlib
import json
import os
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .contract import Cancelled, Plan, digest, require
from .delivery import receive
from .resident_models import ResidentModels
from .manifest import Memory, Original, check_manifest
from .prepare import identity
from .runtime import check_space, private_directory

from .archive_stream import V1 as SCHEMA, V2, Writer


CPU_VIT_SCRATCH = 128 << 20


def cpu_vit_workspace(header):
    """Full-only CPU budget from Scripts.low_ram_loaders.validate_fp32_safetensors."""
    size = header["data_bytes"]
    require(type(size) is int and size > 0 and set(header["dtypes"]) == {"F32"})
    return Memory(size + CPU_VIT_SCRATCH, 0)


@dataclass(frozen=True)
class Inference:
    plan: Plan
    entries: tuple[Original, ...]
    profiles: tuple[dict, ...]

    def __post_init__(self):
        require(type(self.plan) is Plan and self.plan.role in ("tag", "search"))
        check_manifest(self.plan, self.entries)
        require(type(self.profiles) is tuple and self.profiles and
                all(type(p) is dict for p in self.profiles))
        require(self.plan.role != "tag" or len(self.profiles) == 1)
        require(self.plan.profiles_sha256 == digest(self.profiles))


def _check_device(settings, workspace, schema):
    require(set(settings) == {"wd_models", "yolo_models", "device"})
    require(type(workspace) is Memory and workspace.ram > 0)
    require(schema in (SCHEMA, V2))
    device = settings["device"]
    require(type(device) is str and (
        (device == "cuda" and workspace.vram > 0) or
        (device == "cpu" and schema == V2 and workspace.vram == 0)))


def version_pin(settings, workspace, *, schema=SCHEMA):
    from Scripts.optimizer_versions import observed_versions
    from Scripts.inference_plan import file_digest

    # observed_versions already binds the device in the models digest.
    _check_device(settings, workspace, schema)
    code = {name: file_digest(Path(__file__).with_name(name + ".py"))
            for name in ("inference", "inference_core", "inference_export", "prepare", "delivery", "manifest")}
    scripts = Path(__file__).resolve().parents[1] / "Scripts"
    for name in ("region_tagging", "model", "wdv3_timm", "optimizer_parity", "configs", "sam_config",
                 "artifact_store", "workflow_api", "persistent_evidence", "evidence", "region_export",
                 "custom_rules", "tagger_catalog"):
        code[f"Scripts/{name}.py"] = file_digest(scripts / (name + ".py"))
    if schema == V2:
        code["archive_stream"] = file_digest(Path(__file__).with_name("archive_stream.py"))
        code["resident_models"] = file_digest(Path(__file__).with_name("resident_models.py"))
    if settings["device"] == "cpu":
        code["Scripts/low_ram_loaders.py"] = file_digest(scripts / "low_ram_loaders.py")
    return digest(dict(schema=schema, versions=observed_versions(settings), code=code,
                       workspace=asdict(workspace)))


def _write(stream, obj):
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for chunk in encoder.iterencode(obj):
        stream.write(chunk)
    stream.write("\n")


def _series(spec, settings, workspace, available, upload, pins, directory, out, progress,
            cancelled, event, hooks, resident=None):
    def interrupt():
        if cancelled():
            raise Cancelled

    interrupt()
    available().admit(workspace)
    schema = V2 if isinstance(out, Writer) else SCHEMA
    def verify_version():
        require(version_pin(settings, workspace, schema=schema) == spec.plan.versions_sha256)

    verify_version()
    from Scripts.artifact_store import ArtifactStore
    from Scripts.workflow_api import normalized_image
    from .inference_core import admission, calculators

    series = list(calculators(spec, settings, interrupt, hooks,
                              resident=resident))
    # Single ownership from here: every exit path (frame failure, final
    # version/tail failure, close() failure) either returns the series
    # with the resident portion still open for the caller's post-
    # publication capture, or aborts that portion exactly once. No
    # ExitStack: its unwind would run close() outside the abort guard.
    try:
        require(all(c.inference["wd"] == series[0].inference["wd"] for c in series))
        labels = sum(map(len, series[0].categories.values()))
        require(labels > 0)

        def emit(kind, value):
            if schema == SCHEMA:
                _write(out, value)
            elif kind == "frame":
                out.row(value)
            else:
                out.section(kind, value)

        try:
            emit("header", dict(schema=schema, **asdict(spec)))
            start = 0
            for end in spec.plan.ends:
                for i in range(start, end):
                    entry = spec.entries[i]

                    def memory_check(sizes):
                        cost = admission(entry, sizes, labels, workspace, device=settings["device"])
                        if settings["device"] != "cpu":
                            return lambda: available().admit(cost)

                        def check():
                            # The same closure runs before loading, during forward and
                            # on later frames. Never discount scratch or frame buffers.
                            live = series[0].live_pread_bytes()
                            if 0 < live <= workspace.ram - CPU_VIT_SCRATCH:
                                available().admit(Memory(cost.ram - live, 0))
                            else:
                                available().admit(cost)

                        return check

                    interrupt()
                    admit_frame = memory_check([])
                    admit_frame()
                    source = upload(entry.ref) if entry.cdn_md5 is None else nullcontext()
                    with source as stream, receive(entry, stream, cdn_pin=pins.get(entry.ref),
                                                   directory=directory) as verified:
                        facts = identity(verified, entry, available)
                        verified.seek(0)
                        interrupt()
                        admit_frame()
                        with normalized_image(verified) as image, TemporaryDirectory(dir=directory) as tmp:
                            require(image.size == (facts["width"], facts["height"]))
                            store = ArtifactStore(tmp)
                            for j, calc in enumerate(series):
                                admit_frame()
                                calc.wd = series[0].wd
                                row = calc.calculate(store, image, memory_check)
                                if spec.plan.role == "tag":
                                    event(dict(event="caption", ref=entry.ref, caption=row["caption"]))
                                emit("frame", dict(index=i, profile=j, identity=facts, **row))
                                del row
                    progress(i + 1)
                start = end
            interrupt()
        except BaseException:
            if resident is not None:
                resident.abort_portion(series)  # capture nothing on failure
            raise
        verify_version()
        emit("end", dict(end=spec.plan.sha256, counters=[c.counters for c in series]))
        close_error = None
        for calc in reversed(series):
            try:
                calc.close()
            except BaseException as exc:  # keep closing the rest
                close_error = close_error or exc
        if close_error is not None:
            raise close_error
    except BaseException:
        if resident is not None:
            try:
                resident.abort_open_portion(series)
            except BaseException:
                pass
        for calc in reversed(series):
            try:
                calc.close()
            except BaseException:
                pass  # never mask the original failure
        raise
    # No cache commit here: the caller captures into the resident
    # only after fsync + confirmed archive publication (execute).
    return series


def inference_adapter(spec, *, settings, workspace, available, upload, directory, cdn_pins=None,
                      event=None, hooks=None, schema=SCHEMA, resident=None):
    require(schema in (SCHEMA, V2))
    spec, settings = deepcopy(spec), deepcopy(settings)
    require(type(spec) is Inference)
    spec.__post_init__()
    if "device" in settings:
        _check_device(settings, workspace, schema)
    if settings.get("device") == "cpu":
        require(spec.plan.role == "tag" and spec.plan.partition == "ordinary"
                and spec.plan.split_sha256 is None)
    require(resident is None or (type(resident) is ResidentModels
                                  and resident.role == spec.plan.role
                                  and resident.device == settings.get("device")
                                  and not resident.snapshot()["closed"]))
    require(spec.plan.role != "tag" or callable(event))
    pins = dict(cdn_pins or {})
    require(pins == {e.ref: e.commitment for e in spec.entries if e.cdn_md5 is not None})
    directory = Path(directory)
    private_directory(directory)
    target = directory / (spec.plan.sha256 + ".jsonl")
    published = None

    def execute(plan, progress, cancelled):
        nonlocal published
        require(plan == spec.plan and published is None and not target.exists())
        check_space(directory, sum(e.size for e in spec.entries))
        out = NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=directory,
                                 delete=False, suffix=".partial")
        temp = Path(out.name)
        temp_id = (temp.stat().st_dev, temp.stat().st_ino)
        series = None
        linked = False
        result = None
        try:
            with out:
                series = _series(spec, settings, workspace, available, upload, pins, directory,
                                 Writer(out) if schema == V2 else out,
                                 progress, cancelled, event, hooks or {},
                                 resident=resident)
                out.flush()
                os.fsync(out.fileno())
            with temp.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            size = temp.stat().st_size  # measured before the link, never after
            if cancelled():
                raise Cancelled
            os.link(temp, target)  # Atomic, no clobber: publication point.
            linked = True
            result = dict(schema=schema, archive=plan.sha256, sha256=sha, size=size)
        except BaseException:
            if linked:
                # Publication already confirmed atomically; the archive
                # stands. Reconstruct the result from pre-link values
                # and fall through -- no abort, no retry is possible
                # (published is set below before any further step).
                result = result or dict(schema=schema, archive=plan.sha256,
                                        sha256=sha, size=size)
            else:
                if resident is not None and series is not None:
                    # Series succeeded but publication did not: no commit.
                    try:
                        resident.abort_open_portion(series)
                    except BaseException:
                        pass
                raise
        finally:
            # Remove only our own temp inode: before the link that is
            # the partial file; after it, the second hard-link name.
            # The published target name is never touched here.
            try:
                current = temp.stat()
                if (current.st_dev, current.st_ino) == temp_id:
                    temp.unlink(missing_ok=True)
            except OSError:
                pass
        published = result
        if resident is not None:
            # Only now: final version verified, tail emitted, fsynced and
            # the archive atomically published. Capture + account; a
            # capture failure resets the portion but cannot unpublished
            # the archive, so the published result still stands.
            try:
                resident.end_portion(series)
            except BaseException:
                try:
                    resident.abort_open_portion(series)
                except BaseException:
                    pass
        return published.copy()

    def accept(plan, result):
        require(plan == spec.plan and published is not None and result == published)
        require(not target.is_symlink() and target.stat().st_size == published["size"])
        with target.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == published["sha256"])
        return published.copy()

    return execute, accept


def _app(role, *, spec, path, token, journal_id, grants, available, environment_probe=None, **options):
    from .app import create_app
    from .inference_export import Export
    from .uploads import Uploads

    require(type(spec) is Inference and spec.plan.role == role and "hooks" not in options)
    require(callable(environment_probe) if role == "search" else environment_probe is None)
    export = Export(spec, options["directory"], journal_id, options.pop("event", None))
    if role == "tag":
        options["event"] = export.event
    store = Uploads(path.parent / f"{spec.plan.sha256}.inputs", spec, available)
    execute, accept = inference_adapter(spec, available=available, upload=store.open, **options)
    app = create_app(path=path, token=token, journal_id=journal_id, plans=(spec.plan,),
                     grants=grants, executor=execute, acceptance=accept, staging=store,
                     environment_probe=environment_probe)
    store.install(app)
    export.install(app)
    return app


def create_tag_app(**kwargs):
    return _app("tag", **kwargs)


def create_search_app(**kwargs):
    return _app("search", **kwargs)
