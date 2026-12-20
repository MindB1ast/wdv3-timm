"""Production loopback entry point for one pinned CUDA tag/search job.

``python -m wdv3_server.cuda_service {init,serve} CONFIG JOURNAL``

This is the entry the circuit image is expected to run. It serves
exactly one pinned plan (one tag or one search ``Inference`` spec, one
journal) for the lifetime of the process, through the existing
``inference.create_tag_app`` / ``create_search_app`` factories. It is
deliberately separate from the resident series in ``lifecycle``
(prepare-role slots over a control socket with warm reuse across a
session): no session guard and no multi-plan handover lives here.
``build_app`` optionally accepts a caller-owned ``ResidentModels``
(``resident=None`` by default, the unchanged one-shot path) and only
forwards it to the factory; portion begin/end/abort and the owner's
lifetime stay with the inference adapter and the caller respectively --
this module never opens a portion and never closes the owner.

Fail-closed rules, with no CPU fallback anywhere:

* ``device`` must be ``"cuda"`` and ``torch.cuda.is_available()`` must
  hold at startup and on every ``available()`` admission measurement;
* free VRAM is measured live (``torch.cuda.mem_get_info``) and free RAM
  live and cgroup-aware (``runtime.available``) on every call;
* archive schema is always V2 -- there is no config switch for V1;
* ``hooks`` are forbidden: config key sets are exact and no hook is
  ever passed to the inference factories;
* weights, settings, workspace (the operator's model/work-buffer upper
  bound), vocabulary-silenced profiles, grants, CDN pins, paths and
  the journal are all verified before serving; the plan's
  ``versions_sha256`` must equal the live V2 version pin;
* isolation is a real probe (``runtime.observe_environment`` plus the
  journal directory on the probed volume), run at startup for both
  roles and, for search, again on every ``/v1/environment`` request
  through the factory's environment probe. Tag passes no HTTP probe,
  as ``inference`` requires.

Importing this module is light (stdlib plus the dependency-free
contract/manifest/archive constants proven by tests): torch, FastAPI,
uvicorn, Scripts and the inference factories are imported lazily at
the point of use, so config/init failure paths need no heavy stack.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

from .archive_stream import V2 as ARCHIVE_SCHEMA
from .contract import Plan, authorize, is_hex, require
from .manifest import Memory, Original

__all__ = [
    "ARCHIVE_SCHEMA", "available_memory", "build_app", "build_spec",
    "init_journal", "load_config", "main", "validate_config",
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9._~+/-]{32,256}={0,2}")
_PLAN_KEYS = {"protocol", "session_id", "generation", "role", "partition",
              "split_sha256", "inputs", "ends", "profiles_sha256",
              "limits_sha256", "versions_sha256", "vocabulary_sha256"}
_ENTRY_REQUIRED = {"ref", "image_sha256", "size", "ext", "width", "height"}
_BASE_KEYS = {"role", "plan", "entries", "profiles", "grants", "directory",
              "workspace", "settings", "cdn_pins", "ssh_user", "host_pin",
              "volume"}
_WD_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
_CA_FORMER = "animetimm/caformer_b36.dbv4-full"
# Exact byte pin of the reviewed delivery's tagger-source.json
# (audit.remote_package.CONFIG_PINS, mirrored here; no runtime audit import).
_CA_FORMER_SOURCE_SHA256 = (
    "55ac3d56b88dc0bde7e5d0de0ddc0f85c8dc1c9f954a8f0f55405b44a665b9ae")
_REVISION_CACHE = ".cache/huggingface/download/config.json.metadata"
_CA_FORMER_OPS = ["pad_to_size", "resize", "center_crop",
                  "maybe_to_tensor", "normalize"]
# Placement profile root for the pod image (immutable RO mount).  This is
# a code constant, never a config key: client JSON cannot move it (exact
# config key sets reject any such key), and test temp dirs outside the
# placement profile keep the ordinary checks unchanged.
MODELS_PLACEMENT_ROOT = "/models"
# Local mirror of Scripts.tagger_catalog.WD_ALIASES (no HF import here):
# used only to recognise the architecture family a repo must declare.
_WD_ALIASES = {
    "vit": "SmilingWolf/wd-vit-tagger-v3",
    "swinv2": "SmilingWolf/wd-swinv2-tagger-v3",
    "convnext": "SmilingWolf/wd-convnext-tagger-v3",
    "big": "SmilingWolf/wd-eva02-large-tagger-v3",
    "bigvit": "SmilingWolf/wd-vit-large-tagger-v3",
}


def _unique_fields(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs))
    return data


def load_config(path):
    """Operator config JSON with duplicate-key rejection. No other I/O."""
    raw = json.loads(Path(path).read_bytes().decode("utf-8"),
                     object_pairs_hook=_unique_fields)
    require(type(raw) is dict)
    return raw


def _version_pin(settings, workspace):
    """Live V2 version pin (lazy: pulls Scripts only when actually serving)."""
    from .inference import version_pin

    return version_pin(settings, workspace, schema=ARCHIVE_SCHEMA)


def _cuda_free_vram():
    """Live free VRAM in bytes. Fails closed when CUDA is unavailable."""
    try:
        import torch
    except Exception:
        raise ValueError("CUDA unavailable") from None
    require(torch.cuda.is_available())  # never a CPU fallback
    free, total = torch.cuda.mem_get_info()
    require(type(free) is int and type(total) is int and 0 <= free <= total)
    return free


def available_memory():
    """Fresh admission snapshot: cgroup-aware free RAM + live free VRAM."""
    from .runtime import available

    return Memory(available().ram, _cuda_free_vram())


def _check_isolation(validated, journal_path):
    """Real isolation probe: probed volume marker plus storage ownership.

    Both the journal's parent directory and the archive directory must
    actually live on the probed volume (device/inode/mount identity via
    ``same_storage``), not merely share a path prefix.
    """
    from .runtime import observe_environment, same_storage

    environment = observe_environment(validated["ssh_user"],
                                      validated["host_pin"],
                                      validated["volume"])
    same_storage(validated["volume"], Path(journal_path).parent)
    same_storage(validated["volume"], validated["directory"])
    return environment


def _environment_path(journal_path):
    return Path(journal_path).with_name(Path(journal_path).name
                                         + ".cuda-environment")


def _environment_binding(environment, plan_sha256, journal_id):
    """Immutable init->serve binding of boot/volume/node facts to plan+journal."""
    commitment = getattr(environment, "commitment", None)
    require(is_hex(commitment, 64))
    return dict(environment_sha256=commitment, plan_sha256=plan_sha256,
                journal_id=journal_id)


def _read_environment_binding(journal_path):
    path = _environment_path(journal_path)
    require(path.is_file() and not path.is_symlink())
    binding = json.loads(path.read_bytes().decode("utf-8"),
                         object_pairs_hook=_unique_fields)
    require(type(binding) is dict
            and set(binding) == {"environment_sha256", "plan_sha256", "journal_id"}
            and is_hex(binding["environment_sha256"], 64)
            and is_hex(binding["plan_sha256"], 64)
            and is_hex(binding["journal_id"]))
    return binding


def _existing_dir(value):
    try:
        path = Path(value).resolve(strict=True)
    except Exception:
        return None
    return path if path.is_dir() else None


def _existing_file(value, suffixes=()):
    try:
        path = Path(value).resolve(strict=True)
    except Exception:
        return None
    if not path.is_file():
        return None
    return path if not suffixes or path.suffix.lower() in suffixes else None


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_wd_preprocess(folder, repo, caformer, config, pretrained, tagger,
                         pinned_revisions):
    """Applicable preprocess + revision pin, mirroring the stock loaders.

    ``build_transform`` applies ``preprocess.json:test`` for animetimm
    repos (and whenever the file exists); the applied metadata is the
    InputProfile over those operations. ``optimizer_executor`` then
    compares every pinned ``tagger.preprocess`` key against that
    metadata. Revision provenance follows ``load_tagger_metadata``:
    ``tagger-source.json`` revision wins, else the first line of the
    Hub download cache record. The delivery rule for CAFormer (no
    runtime audit import) mirrors ``remote_package``: profiles must
    agree on one 40-hex revision pin, an unpinned profile is refused
    while a cache record exists, and a pinned revision must equal the
    actual one -- absence or mismatch rejects before acceptance.
    """
    source = {}
    source_path = folder / "tagger-source.json"
    if caformer:  # mandatory presence + exact reviewed bytes, no bypass
        require(source_path.is_file() and not source_path.is_symlink()
                and _file_sha256(source_path) == _CA_FORMER_SOURCE_SHA256)
    if source_path.is_file():
        try:
            source = json.loads(source_path.read_text(encoding="utf-8"))
        except Exception:
            raise ValueError("invalid pod contract") from None
        require(type(source) is dict and source.get("repo_id") == repo)
        if caformer:  # reviewed delivery: exactly {"repo_id": WD}
            require(source == {"repo_id": _CA_FORMER})
    cache_path = folder / _REVISION_CACHE
    actual_revision = source.get("revision")
    if actual_revision is None and cache_path.is_file():
        first = cache_path.read_text(encoding="utf-8", errors="strict")
        actual_revision = first.splitlines()[0] if first.splitlines() else None
    pinned = tagger["preprocess"].get("revision")
    require(pinned is None or (type(pinned) is str
                               and re.fullmatch(r"[0-9a-f]{40}", pinned)))
    seen = pinned_revisions.setdefault(tagger["model"], set())
    seen.add(pinned)
    require(len(seen) == 1)
    if pinned is not None:
        require(actual_revision == pinned)
    elif caformer:
        require(not cache_path.is_file() and not cache_path.is_symlink())
    if caformer:
        require(config.get("architecture") == "caformer_b36"
                and pretrained.get("input_size") == [3, 384, 384])
    preprocess_path = folder / "preprocess.json"
    applicable = preprocess_path.is_file() or repo.startswith("animetimm/")
    if repo.startswith("animetimm/"):
        require(preprocess_path.is_file())
    derived = dict(repo_id=repo,
                   input_size=pretrained.get("input_size"),
                   schema_version=1, dtype="float32", layout="CHW",
                   batch_layout="NCHW", pixel_range=[0.0, 1.0],
                   revision=actual_revision)
    if not applicable:
        # Legacy SmilingWolf timm transform: operations/fingerprint are
        # not derivable without building it; check only derivable keys.
        derived.update(color_order="BGR", source="config.json:pretrained_cfg")
        for key, value in tagger["preprocess"].items():
            if key in derived:
                require(derived[key] == value)
        return
    try:
        preprocess = json.loads(preprocess_path.read_text(encoding="utf-8"))
    except Exception:
        raise ValueError("invalid pod contract") from None
    require(type(preprocess) is dict
            and type(preprocess.get("test")) is list and preprocess["test"])
    operations = preprocess["test"]
    require(all(type(op) is dict and type(op.get("type")) is str
                for op in operations))
    if caformer:
        require(preprocess.get("test") == preprocess.get("val")
                and [op["type"] for op in operations] == _CA_FORMER_OPS)
    for op in operations:
        if op["type"] == "normalize":
            require(len(op.get("mean", [])) == 3 and len(op.get("std", [])) == 3
                    and all(type(n) in (int, float) and n > 0
                            for n in op["std"]))
        elif op["type"] == "maybe_to_tensor":
            require(set(op) == {"type"})
    # Fingerprint over the canonical InputProfile JSON (tagger_profile).
    operations_json = json.dumps(operations, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False)
    body = dict(repo_id=repo, input_size=list(derived["input_size"]),
                color_order="RGB", source="preprocess.json:test",
                operations_json=operations_json, dtype="float32",
                layout="CHW", batch_layout="NCHW", pixel_range=[0.0, 1.0],
                schema_version=1, revision=actual_revision)
    derived.update(color_order="RGB", source="preprocess.json:test",
                   operations=operations,
                   fingerprint=hashlib.sha256(
                       json.dumps(body, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode()).hexdigest())
    for key, value in tagger["preprocess"].items():
        require(derived.get(key) == value)


def _check_profiles(normalized_profiles, wd_models, yolo_models, plan,
                    vocabulary_sha256):
    """Real validate_profile output checked against weights before any job.

    Per profile: the configured WD folder for its tagger model must exist
    in settings, carry config.json (architecture family, num_classes,
    tags order, pretrained_cfg) consistent with selected_tags.csv, the
    CSV hash must equal the plan vocabulary pin, and any tagger
    weights/labels pins must match the files. Enabled detectors must be
    person/face YOLO bound in settings (the only kind the inference
    calculators admit), with their model hash honoured when pinned.
    """
    pinned_revisions = {}
    for profile in normalized_profiles:
        tagger = profile["tagger"]
        folder = wd_models.get(tagger["model"])
        require(folder is not None)
        folder = _existing_dir(folder)
        require(folder is not None)
        # weights_sha256 semantics (optimizer_executor._preflight_wd): the
        # pin is over the first existing weights file, safetensors before bin.
        weights = next((folder / f for f in _WD_WEIGHTS
                        if (folder / f).is_file()), None)
        require(weights is not None)
        csv_path = folder / "selected_tags.csv"
        config_path = folder / "config.json"
        require(csv_path.is_file() and config_path.is_file())
        require(_file_sha256(csv_path) == vocabulary_sha256 == plan.vocabulary_sha256)
        if tagger["weights_sha256"] is not None:
            require(_file_sha256(weights) == tagger["weights_sha256"])
        if tagger["labels_sha256"] is not None:
            require(_file_sha256(csv_path) == tagger["labels_sha256"])
        repo = _WD_ALIASES.get(tagger["model"], tagger["model"])
        caformer = repo == _CA_FORMER
        if caformer:  # delivery pins are mandatory for this repo
            require(tagger["weights_sha256"] is not None
                    and tagger["labels_sha256"] is not None)
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            raise ValueError("invalid pod contract") from None
        require(type(config) is dict)
        # The stock dictionary may carry many extra measurement columns
        # (the reviewed CAFormer file has 21); accept them byte-for-byte
        # untouched, but require unambiguous name/category and sound rows.
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                fieldnames = reader.fieldnames or []
                rows = list(reader)
        except Exception:
            raise ValueError("invalid pod contract") from None
        require("name" in fieldnames and "category" in fieldnames
                and len(set(fieldnames)) == len(fieldnames))
        require(rows and all(
            None not in row and all(v is not None for v in row.values())
            and type(row["name"]) is str and row["name"]
            and row["category"] in {"0", "4", "9"} for row in rows))
        names = [r["name"] for r in rows]
        require(len(set(names)) == len(names))
        require(config.get("num_classes") == len(names))
        if "tags" in config:  # real form: the full ordered tag list
            require(type(config["tags"]) is list
                    and all(type(t) is str for t in config["tags"])
                    and config["tags"] == names)
        pretrained = config.get("pretrained_cfg")
        require(type(pretrained) is dict and "input_size" in pretrained)
        if repo.startswith("SmilingWolf/"):
            require(all(k in pretrained for k in ("mean", "std", "interpolation")))
        architecture = config.get("architecture")
        require(type(architecture) is str and architecture)
        family = next((p for p in ("swinv2_", "convnext_", "eva02_", "vit_")
                       if p.rstrip("_") in repo), None)
        if family is not None:
            require(architecture.startswith(family))
        _check_wd_preprocess(folder, repo, caformer, config, pretrained,
                             tagger, pinned_revisions)
        for detector in profile["detectors"]:
            if not detector["enabled"]:
                continue
            require(detector["kind"] == "yolo"
                    and detector["name"].lower() in ("person", "face"))
            weights_path = yolo_models.get(detector["model_path"])
            require(weights_path is not None)
            if detector["model_sha256"] is not None:
                require(_file_sha256(weights_path) == detector["model_sha256"])


def _resolve_or_refuse(path):
    try:
        return Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        require(False)


def _check_models_physical(settings, root=MODELS_PLACEMENT_ROOT):
    """Physical containment for settings paths in the /models placement profile.

    Only paths under the logical ``/models`` prefix are governed here
    (the lifecycle slots always are; standalone configs pointing at
    operator-local temp trees keep the ordinary existence/hash checks).
    For those, before any model/metadata/revision file is read: each
    path must resolve inside the resolved placement root, no ``..``
    component is allowed, and no symlink component or entry anywhere
    under the root -- model files, nested metadata and revision records
    included -- may exist at all.  Directory-listing errors (including
    unreadable nested directories) refuse via ``onerror`` instead of
    being swallowed by ``os.walk``.  The check only stats/lists; the
    placement mount is read-only and is never written to.
    """
    root = Path(root)
    values = [value for group in ("wd_models", "yolo_models")
              for value in settings[group].values()]
    applicable = [value for value in values
                  if PurePosixPath(str(value)).is_relative_to("/models")]
    if not applicable:
        return
    require(root.is_dir() and not root.is_symlink())
    resolved_root = _resolve_or_refuse(root)
    for value in applicable:
        logical = PurePosixPath(str(value))
        require(".." not in logical.parts)
        physical = resolved_root.joinpath(*logical.relative_to("/models").parts)
        current = resolved_root
        for part in logical.relative_to("/models").parts:
            current = current / part
            require(not current.is_symlink())
        require(_resolve_or_refuse(physical).is_relative_to(resolved_root))

    def _walk_error(error):
        raise ValueError(f"cannot list models tree: {error}") from error

    for current, dirs, files in os.walk(resolved_root, onerror=_walk_error):
        for name in (*dirs, *files):
            entry = Path(current) / name
            require(not entry.is_symlink())
            require(_resolve_or_refuse(entry).is_relative_to(resolved_root))


def validate_config(raw, *, action):
    """Structural, weights, path, grant and version checks for one plan.

    Returns normalized values (Plan/Original/Memory/Path settings).
    Raises ``ValueError`` on any mismatch; nothing is started here.
    """
    require(action in ("init", "serve") and type(raw) is dict)
    expected = set(_BASE_KEYS) | ({"token", "journal_id"} if action == "serve"
                                  else set())
    require(set(raw) == expected and "hooks" not in raw)
    role = raw["role"]
    require(role in ("tag", "search"))

    plan_raw = raw["plan"]
    require(type(plan_raw) is dict and set(plan_raw) == _PLAN_KEYS)
    plan = Plan(**dict(plan_raw, inputs=tuple(plan_raw["inputs"]),
                       ends=tuple(plan_raw["ends"])))
    require(plan.role == role)

    require(type(raw["entries"]) is list and raw["entries"])
    entries = []
    for item in raw["entries"]:
        require(type(item) is dict
                and _ENTRY_REQUIRED <= set(item) <= _ENTRY_REQUIRED | {"cdn_md5"})
        entries.append(Original(**item))
    entries = tuple(entries)

    require(type(raw["profiles"]) is list and raw["profiles"]
            and all(type(p) is dict for p in raw["profiles"]))
    profiles = tuple(raw["profiles"])
    require(role != "tag" or len(profiles) == 1)
    # Real profile validation (mandatory char_threshold, detector and
    # threshold shapes). The pinned raw profiles stay authoritative for
    # Inference; the normalized form drives the pre-flight checks below
    # (calculators normalize again idempotently at execution).
    from manager.optimizer_contract import validate_profile

    normalized_profiles = tuple(validate_profile(p) for p in profiles)

    grants = raw["grants"]
    require(authorize((plan,), grants) == {plan.sha256: plan})

    require(type(raw["cdn_pins"]) is dict and raw["cdn_pins"] == {
        e.ref: e.commitment for e in entries if e.cdn_md5 is not None})

    workspace_raw = raw["workspace"]
    require(type(workspace_raw) is dict and set(workspace_raw) == {"ram", "vram"}
            and all(type(workspace_raw[k]) is int and workspace_raw[k] > 0
                    for k in workspace_raw))
    workspace = Memory(workspace_raw["ram"], workspace_raw["vram"])

    settings_raw = raw["settings"]
    require(type(settings_raw) is dict
            and set(settings_raw) == {"wd_models", "yolo_models", "device"}
            and settings_raw["device"] == "cuda")
    require(type(settings_raw["wd_models"]) is dict and settings_raw["wd_models"]
            and type(settings_raw["yolo_models"]) is dict)
    # /models placement profile: physical containment incl. symlink ban,
    # before any model/metadata/revision file is read below.  The root
    # is the code constant above -- never a JSON-selected alternative.
    _check_models_physical(settings_raw, MODELS_PLACEMENT_ROOT)
    wd_models = {}
    for name, value in settings_raw["wd_models"].items():
        require(type(name) is str and name and type(value) is str
                and Path(value).is_absolute())
        folder = _existing_dir(value)
        require(folder is not None
                and any((folder / f).is_file() for f in _WD_WEIGHTS)
                and (folder / "selected_tags.csv").is_file()
                and (folder / "config.json").is_file())
        wd_models[name] = Path(value)
    yolo_models = {}
    for name, value in settings_raw["yolo_models"].items():
        require(type(name) is str and name and type(value) is str
                and Path(value).is_absolute())
        require(_existing_file(value, (".pt", ".pth")) is not None)
        yolo_models[name] = Path(value)
    settings = dict(wd_models=wd_models, yolo_models=yolo_models, device="cuda")
    _check_profiles(normalized_profiles, wd_models, yolo_models, plan,
                    plan.vocabulary_sha256)

    directory_raw, volume_raw = raw["directory"], raw["volume"]
    require(type(directory_raw) is str and Path(directory_raw).is_absolute()
            and type(volume_raw) is str and Path(volume_raw).is_absolute())
    require(type(raw["ssh_user"]) is str and raw["ssh_user"]
            and type(raw["host_pin"]) is str and raw["host_pin"])

    token = journal_id = None
    if action == "serve":
        token, journal_id = raw["token"], raw["journal_id"]
        require(type(token) is str and _TOKEN_RE.fullmatch(token) is not None
                and is_hex(journal_id))

    require(_version_pin(settings, workspace) == plan.versions_sha256)
    return dict(role=role, plan=plan, entries=entries, profiles=profiles,
                profiles_normalized=normalized_profiles,
                grants=grants, directory=Path(directory_raw),
                workspace=workspace, settings=settings,
                cdn_pins=raw["cdn_pins"], ssh_user=raw["ssh_user"],
                host_pin=raw["host_pin"], volume=Path(volume_raw),
                token=token, journal_id=journal_id)


def build_spec(validated):
    """The single pinned Inference spec (lazy inference import, no hooks)."""
    from .inference import Inference

    return Inference(validated["plan"], validated["entries"],
                     validated["profiles"])


def _check_journal_path(path, *, expect_exists):
    require(path.is_absolute())
    bindings = path.with_name(path.name + ".bindings")
    environment = _environment_path(path)
    if expect_exists:
        require(path.is_file() and not path.is_symlink()
                and bindings.is_file() and not bindings.is_symlink()
                and environment.is_file() and not environment.is_symlink())
    else:
        require(not path.exists() and not path.is_symlink()
                and not bindings.exists() and not bindings.is_symlink()
                and not environment.exists() and not environment.is_symlink())


def init_journal(raw, journal_path):
    """Verify config/CUDA/isolation, then create the one-plan journal."""
    from .journal import initialize
    from .runtime import private_directory

    validated = validate_config(raw, action="init")
    journal_path = Path(journal_path)
    require(journal_path.is_absolute())
    private_directory(journal_path.parent)
    private_directory(validated["directory"])
    _check_journal_path(journal_path, expect_exists=False)
    environment = _check_isolation(validated, journal_path)
    available_memory().admit(validated["workspace"])
    spec = build_spec(validated)
    journal_id = initialize(journal_path, (spec.plan,), validated["grants"])
    # Immutable environment binding for this plan/journal, written once.
    binding = _environment_binding(environment, spec.plan.sha256, journal_id)
    with _environment_path(journal_path).open("x", encoding="utf-8") as out:
        json.dump(binding, out, ensure_ascii=False, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    return journal_id


def _check_resident(resident, validated):
    """Operator-passed resident owner must match this plan before any factory.

    Mirrors ``inference.inference_adapter`` exactly (exact type, role,
    device, not closed); the factory-side check remains as a second
    line. ``resident=None`` is the unchanged one-shot path. The owner is
    Python-API only -- never a config key, so client JSON cannot name
    one -- and it is neither used to open a portion nor closed here.
    """
    if resident is None:
        return
    from .resident_models import ResidentModels

    require(type(resident) is ResidentModels
            and resident.role == validated["role"]
            and resident.device == validated["settings"]["device"]
            and not resident.snapshot()["closed"])


def build_app(raw, journal_path, *, resident=None, preview=None):
    """Verify everything, then build the one-plan tag/search FastAPI app.

    ``resident`` is an optional caller-owned ``ResidentModels`` for this
    plan's role/device, forwarded to the real factory (and thus to
    ``inference_adapter``) only when given; the default ``None`` keeps
    the one-shot path byte-for-byte: no ``resident`` kwarg is passed.
    ``preview`` is a private final-slot handoff from CudaInference only.

    The journal database is deliberately *not* opened here: ``Journal``
    only gains its inode/connection inside ``serve()``, which the app
    lifespan enters exactly once when the server starts. Opening a
    transaction beforehand would fail (attributes do not exist yet) or,
    worse, double-open under exclusive locks. A wrong journal is
    therefore refused at lifespan startup, not here.
    """
    from .runtime import private_directory

    validated = validate_config(raw, action="serve")
    journal_path = Path(journal_path)
    require(journal_path.is_absolute())
    _check_resident(resident, validated)  # role/device/closed before any work
    if preview is not None:
        from .cuda_preview import _FinalPreview

        require(type(preview) is _FinalPreview and resident is not None
                and validated["role"] == "search")
    private_directory(journal_path.parent)  # must already exist (journal does)
    _check_journal_path(journal_path, expect_exists=True)
    require(validated["directory"].is_dir()
            and not validated["directory"].is_symlink())
    available_memory().admit(validated["workspace"])  # fail closed pre-serve
    environment = _check_isolation(validated, journal_path)
    spec = build_spec(validated)
    expected_binding = _environment_binding(
        environment, spec.plan.sha256, validated["journal_id"])
    require(_read_environment_binding(journal_path) == expected_binding)
    if validated["role"] == "search":
        if preview is None:
            from .inference import create_search_app as factory
        else:
            from .report_preview_route import create_search_app as factory
        probe = lambda: _check_isolation(validated, journal_path)
    else:
        from .inference import create_tag_app as factory
        probe = None
    kwargs = dict(spec=spec, path=journal_path, token=validated["token"],
                  journal_id=validated["journal_id"],
                  grants=validated["grants"], available=available_memory,
                  directory=validated["directory"],
                  settings=validated["settings"],
                  workspace=validated["workspace"],
                  cdn_pins=validated["cdn_pins"], schema=ARCHIVE_SCHEMA)
    if probe is not None:
        kwargs["environment_probe"] = probe
    if resident is not None:
        kwargs["resident"] = resident
    if preview is not None:
        kwargs.update(preview.claim(spec, validated["journal_id"], validated["token"], environment))
    # No queue.transaction()/serve() here: the single opening of this
    # journal for this process is the app lifespan's Journal.serve().
    return factory(**kwargs)


def _serve(app):
    """Loopback-only serve (lazy uvicorn import; tests substitute this seam)."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8189, workers=1,
                access_log=False, proxy_headers=False)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wdv3_server.cuda_service")
    parser.add_argument("action", choices=("init", "serve"))
    parser.add_argument("config", type=Path)
    parser.add_argument("journal", type=Path, nargs="?")
    args = parser.parse_args(argv)
    if args.journal is None:
        parser.error("absolute journal path required")
    try:
        raw = load_config(args.config)
        if args.action == "init":
            print(init_journal(raw, args.journal))
        else:
            _serve(build_app(raw, args.journal))
    except Exception as exc:  # fail closed, generic message, no paths leaked
        print(f"cuda_service: {type(exc).__name__} (refused)", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
