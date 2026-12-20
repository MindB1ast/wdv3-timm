"""Single-use CUDA series. Run from the verified Linux bundle only."""

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

from audit.remote_package import CODE, LIMITS, ROOT, WD, YOLO, CONFIG_PINS, canonical, regular
from audit.remote_package import REVISION_PATH, revision_bytes, operation, campaign, COHORT_OPERATION
from Scripts.artifact_store import ArtifactStore, canonical_bytes, sha256
from Scripts.inference_plan import Stage, model_identity
from Scripts.optimizer_executor import CandidateExecutor
from Scripts.optimizer_versions import observed_versions


class Blocked(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise Blocked(reason)


def bundle(path, expected):
    raw = regular(path / "plan.json").read_bytes()
    require(sha256(raw) == expected, "package_digest")
    plan = json.loads(raw)
    try:
        operation(plan)
    except (KeyError, TypeError, ValueError) as exc:
        raise Blocked("invalid_package") from exc
    require(plan["device"] == "cuda"
            and set(plan["profiles"]) == set("ABCDEF"), "pilot_required")
    require(ROOT == path / "code", "wrong_installation")
    required = {f"code/{name}" for name in CODE}
    required.update(f"models/{name}" for name in YOLO.values())
    required.update(f"models/wd/{name}" for name in
                    ("config.json", "model.safetensors", "preprocess.json", "selected_tags.csv"))
    for frame in plan["frames"]:
        require(re.fullmatch(r"[a-f0-9]{64}\.[a-z0-9]+", frame["id"]), "frame_id")
        name = "inputs/" + frame["id"]
        require(plan["files"][name]["sha256"] == frame["image_sha256"], "frame_digest")
        required.add(name)
    for name, pin in CONFIG_PINS.items():
        required.add("models/wd/" + name)
        require(plan["files"]["models/wd/" + name]["sha256"] == pin, "metadata_pin")
    revision = revision_bytes(plan["profiles"])
    if revision is not None:
        name = "models/wd/" + REVISION_PATH
        required.add(name)
        require(plan["files"].get(name) == dict(bytes=len(revision), sha256=sha256(revision)),
                "revision_pin")
    require(set(plan["files"]) == required, "file_set")
    for name in required:
        info = plan["files"][name]
        with regular(path / name).open("rb") as stream:
            require(os.fstat(stream.fileno()).st_size == info["bytes"]
                    and hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"],
                    "file_changed")
    return plan


def transformers_version():
    try:
        return importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return None


def installation(settings):
    import psutil
    import torch

    require(sys.platform == "linux" and sys.version_info[:2] == (3, 11)
            and platform.machine() == "x86_64", "platform")
    packages = {}
    for line in (ROOT / "audit/remote_package_linux.lock").read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            packages[name] = importlib.metadata.version(name)
            require(packages[name] == expected, "runtime_version")
    require(torch.version.cuda == "12.6" and torch.cuda.is_available()
            and torch.cuda.device_count() == 1, "cuda_unavailable")
    return dict(python=platform.python_version(), cuda=torch.version.cuda,
                ram_mib=psutil.virtual_memory().total // 2**20,
                vram_mib=torch.cuda.get_device_properties(0).total_memory // 2**20,
                gpu=torch.cuda.get_device_name(0), packages=packages,
                transformers=transformers_version(), versions=observed_versions(settings))


def check_action(action, environment=None):
    require(action["stage"] in ("wd_full", "wd_crop", "yolo_geometry"), "stage")
    model = action["model"]
    require(model["compute"] == {"device": "cuda"}, "cpu_substitution")
    identity = model_identity(model)
    require(identity and identity["compute"] == model["compute"], "model_identity")
    if environment is not None:
        require(identity["engines"]["transformers"] == environment["transformers"],
                "transformers_key_mismatch")
    loader = "yolo" if action["stage"] == "yolo_geometry" else "wd"
    model_key = sha256(canonical_bytes(dict(loader=loader, identity=identity)))
    stage = Stage(action["stage"], action["inputs"], tuple(action["dependencies"]),
                  model=model, version=action["version"])
    require(stage.key == action["computation_key"] and model_key == action["model_key"],
            "incompatible_key")
    if loader == "yolo":
        source = action["dispatch"]["source_spec"]
        require(source["name"] == action["source"] and source["name"] in YOLO
                and source["model"] == model, "source_mismatch")
    return loader


def authorization(executor, plan, binding, environment):
    op = operation(plan)
    previous = "previous_journal_sha256"
    if op == COHORT_OPERATION:
        previous = "campaign_sha256"
        require(binding.get(previous) == campaign(plan)
                and binding.get("package_sha256") == sha256(canonical(plan)), "wrong_campaign")
    require(set(binding) == {"node", "generation", "session", "package_sha256", "expires",
                             previous, "transfer_sha256", "runtime_sha256"}
            and all(re.fullmatch("[a-f0-9]{64}", value) for name, value in binding.items()
                    if name.endswith("_sha256"))
            and binding["node"] and type(binding["generation"]) is int and binding["generation"] > 0
            and binding["session"] and type(binding["expires"]) is int
            and binding["expires"] > time.time(), "invalid_authorization_context")
    require(sha256(canonical(runtime_identity(environment))) == binding["runtime_sha256"],
            "runtime_changed")
    require(executor.device == "cuda" and executor.schedule == "frame", "cpu_substitution")
    limits = plan["limits"]
    require(set(limits) == set(LIMITS) and all(type(n) is int and 0 < n <= LIMITS[key]
                                                for key, n in limits.items()), "limits")
    initial = executor.plan_series(plan["profiles"], plan["frames"])
    require(not initial["issues"] and initial["actions"], "preflight")
    keys = {}
    for action in initial["actions"]:
        check_action(action, environment)
        require(action["status"] == "missing" and action["stage"] != "wd_crop", "unclean_store")
        keys[action["computation_key"]] = action["model_key"]
    require(len(keys) == 3 * len(plan["frames"]) and len(set(keys.values())) == 3, "initial_keys")
    return dict(operation=op, device="cuda", **binding,
                environment=environment, limits=limits, initial_keys=keys)


def runtime_identity(environment):
    return dict(python=".".join(environment["python"].split(".")[:2]),
                cuda=environment["cuda"], versions=environment["packages"], gpu=environment["gpu"],
                ram_mib=environment["ram_mib"], vram_mib=environment["vram_mib"])


def record(stream, **event):
    stream.write(canonical(dict(event, at=time.time())) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


@contextmanager
def worker_slot(confirmation):
    """One Linux service account per node, including across bundle copies."""
    import fcntl

    state = Path.home() / ".wdv3-remote"
    state.mkdir(mode=0o700, exist_ok=True)
    with (state / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (state / confirmation).open("xb") as receipt:
            record(receipt, event="claimed")
        yield


@contextmanager
def consume(path, permit, confirmation, actual=None, *, terminal=None):
    digest = sha256(canonical(permit))
    require(permit["operation"] == (COHORT_OPERATION if terminal is not None else "remote-cuda-v1")
            and confirmation == digest,
            "confirmation_mismatch")
    require(time.time() < permit["expires"], "expired")
    with path.open("xb") as stream:
        record(stream, event="consumed", digest=digest, permit=permit)
        try:
            yield stream
        except BaseException as exc:
            reason = str(exc) if isinstance(exc, Blocked) else type(exc).__name__
            record(stream, event="stopped", reason=reason, actual=actual)
            raise
        else:
            record(stream, event="complete", actual=actual, **(terminal or {}))


def repeat_digest(result, plan, pins, approval):
    """Same projection on both hosts. Check host-local artifact IDs before hashing."""
    ids = {frame["id"] for frame in plan["frames"]}
    seen, cells = {}, {}

    def zero(row):
        counts = row["costs"]["model_calls"]
        require(row["complete"] is True and {"wd_load", "wd_inference", "yolo_load",
                "yolo_inference", "sam_inference"} <= counts.keys()
                and all(type(v) is int and v == 0 for v in counts.values()), "repeat_calls")

    zero(result)
    require(result["mode"] == "reuse_only" and set(result["results"]) == set("ABCDEF"), "repeat")
    for letter, row in result["results"].items():
        zero(row)
        require(set(row["frames"]) == ids, "repeat_frames")
        sources = {d["name"] for d in plan["profiles"][letter]["detectors"] if d["enabled"]}
        cells[letter] = {}
        for ident, frame in row["frames"].items():
            require(frame["complete"] is True and set(frame["regions"]) == sources
                    and {s["name"] for s in frame["geometry"]["yolo"]} == sources
                    and not frame["geometry"].get("sam"), "repeat_sources")
            keys = []
            for action in frame["actions"]:
                key = action["computation_key"]
                require(action["status"] == "reused" and pins[key] == action["artifact_id"], "repeat_pin")
                seen[key] = pins[key]
                keys.append(key)
            require(keys, "empty_repeat")
            cells[letter][ident] = sha256(canonical([sorted(keys), frame["merged_tags"],
                                                     frame["regions"], frame["parity"]]))
    require(seen == pins and pins, "repeat_coverage")
    return dict(approval=approval, count=len(ids)*6, cells_sha256=sha256(canonical(cells)))


def run(path, binding, confirmation=None):
    from audit.remote_cuda_groups import Guard

    path = path.resolve(strict=True)
    plan = bundle(path, binding["package_sha256"])
    settings = dict(wd_models={WD: str(path / "models/wd")},
                    yolo_models={name: str(path / "models" / name) for name in YOLO.values()},
                    device="cuda")
    environment = installation(settings)
    store = ArtifactStore(path / "inputs", path / "results")
    executor = CandidateExecutor(store, schedule="frame", **settings)
    permit = authorization(executor, plan, binding, environment)
    if confirmation is None:
        return dict(permit=permit, confirm_sha256=sha256(canonical(permit)))
    require(confirmation == sha256(canonical(permit)), "confirmation_mismatch")
    actual = {}
    terminal = {} if permit["operation"] == COHORT_OPERATION else None
    with worker_slot(confirmation), consume(path / "cuda.jsonl", permit, confirmation, actual,
                                            terminal=terminal) as stream:
        guard = Guard(permit, stream, store)
        guard.actual = actual
        result = executor.run_series(plan["profiles"], plan["frames"], mode="reuse",
                                     low_ram={"group_runner": guard})
        guard.check()
        require(result["complete"] and all(row["complete"] for row in result["results"].values()),
                "incomplete_series")
        if terminal is not None:
            del result
            log = regular(path / "cuda.jsonl").read_bytes()
            origins = {row["key"]: row["artifact_id"] for row in map(json.loads, log.splitlines())
                       if row["event"] == "published"}
            require(origins.keys() == guard.spent, "wrong_publications")
            result = executor.run_series(plan["profiles"], plan["frames"], mode="reuse_only")
            terminal["repeat"] = repeat_digest(result, plan, origins, confirmation)
            require(regular(path / "cuda.jsonl").read_bytes() == log, "journal_changed")
            guard.check()
        return result


def main(protocol=None):
    if len(sys.argv) != 1:
        raise SystemExit("use the local audit.remote_cuda_control controller")
    request = json.load(sys.stdin)
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    result = run(ROOT.parent, request["binding"], request["confirmation"])
    print(json.dumps(result if not request["confirmation"] else {"complete": result["complete"]}),
          file=protocol, flush=True)


if __name__ == "__main__":
    from audit.remote_cuda import main as entry
    entry()
