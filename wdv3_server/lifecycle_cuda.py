"""Provisioned, upload-only CUDA slots. No HTTP or rental authority here."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
import shutil

from .contract import Plan, authorize, digest, is_hex, require
from .manifest import Memory, Original, RESERVE

PROFILE = "linux-cuda-v1"
READY = "cuda-runtime-ready"
MODELS_ROOT = "/models"


def _check_models_physical(settings, root=None):
    """Delegate to the shared cuda_service physical /models check.

    One implementation guards every read path (lifecycle ``app()``
    before ``build_app``, and ``cuda_service`` init/serve validation):
    resolved containment under the placement root plus a ban on any
    symlink component or nested entry, walk failures refused.  The
    root defaults to this module's ``MODELS_ROOT`` mount constant --
    never a value from client JSON (slot configs are exact-keyed).
    """
    from .cuda_service import _check_models_physical as _shared

    return _shared(settings, MODELS_ROOT if root is None else root)


def resources_pin(role, slots, limits, *, preview=None):
    """Computed independently by the operator over the exact provisioned template."""
    code = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in ("lifecycle", "lifecycle_cuda", "cuda_service")}
    body = dict(profile=PROFILE, role=role, slots=slots, limits=limits, code=code)
    if preview is not None:
        from .cuda_preview import PreviewBinding

        require(role == "search" and type(preview) is PreviewBinding)
        body["preview_sha256"] = digest(preview.private_record())
    return digest(body)


def launch_manifest(role, limits, resources, slots, key_hash):
    return dict(profile=PROFILE, role=role, image=limits["image"], memory=limits["memory"],
                host=limits["host_sha256"],
                node=limits["node"], environment=limits["environment"], resources=resources,
                key=key_hash, slots=slots, deadline=max(limits["untils"]))


class CudaInference:
    """One role and one owner. A slot never supplies a callable or an executor."""

    ready = READY

    def __init__(self, config, *, preview=None):
        from . import cuda_service
        from .inference import Inference

        require(set(config) == {"profile", "role", "slots", "limits", "control_key", "binding", "deadline"})
        require(config["profile"] == PROFILE and config["role"] in ("tag", "search"))
        self.role = config["role"]
        self.binding = deepcopy(config["binding"])
        require(set(self.binding) == {"instance_id", "session", "generation", "deadline"}
                and is_hex(self.binding["session"]) and type(self.binding["generation"]) is int
                and self.binding["generation"] > 0 and type(self.binding["instance_id"]) is str
                and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", self.binding["instance_id"])
                and type(self.binding["deadline"]) in (int, float) and math.isfinite(self.binding["deadline"]))
        self.slots = deepcopy(config["slots"])
        require(type(self.slots) is list and self.slots and is_hex(config["control_key"], 64))
        self.key_hash = hashlib.sha256(bytes.fromhex(config["control_key"])).hexdigest()
        limits = self.limits = deepcopy(config["limits"])
        require(set(limits) == {"image", "node", "environment", "host_sha256", "memory", "ram", "vram", "disk",
                                "max_entries", "max_bytes", "untils", "search_inputs_sha256"})
        require(all(is_hex(limits[k], 64) for k in ("image", "node", "environment", "host_sha256")))
        require(all(type(limits[k]) is int and limits[k] > 0
                    for k in ("memory", "ram", "vram", "disk", "max_entries", "max_bytes")))
        require(limits["max_bytes"] + RESERVE <= limits["memory"] and limits["ram"] <= limits["memory"])
        untils = limits["untils"]
        require(type(untils) is list and len(untils) == len(self.slots)
                and all(type(t) is int and 0 < t <= config["deadline"] for t in untils)
                and untils == sorted(untils) and untils[-1] == config["deadline"])
        self.plans = []
        images, refs, variants = set(), set(), set()
        first = self.slots[0]
        for raw in self.slots:
            require(set(raw) == cuda_service._BASE_KEYS | {"journal_id", "token"})
            require(type(raw["token"]) is str and cuda_service._TOKEN_RE.fullmatch(raw["token"]))
            require(type(raw["entries"]) is list and type(raw["profiles"]) is list)
            row = raw["plan"]
            plan = Plan(**dict(row, inputs=tuple(row["inputs"]), ends=tuple(row["ends"])))
            require(plan.role == raw["role"] == self.role and raw["cdn_pins"] == {})
            require(is_hex(raw["journal_id"]) and raw["token"] != config["control_key"])
            require(raw["volume"] == "/state" and raw["directory"] == f"/state/{plan.sha256}/export")
            require(set(raw["settings"]) == {"device", "wd_models", "yolo_models"}
                    and raw["settings"]["device"] == "cuda" and raw["settings"]["wd_models"])
            require(all(raw[k] == first[k] for k in ("ssh_user", "host_pin", "settings", "workspace")))
            for group in ("wd_models", "yolo_models"):
                for path in raw["settings"][group].values():
                    model = PurePosixPath(path)
                    require(model.is_relative_to("/models") and ".." not in model.parts)
            require(all(row[k] == first["plan"][k] for k in
                        ("split_sha256", "versions_sha256", "vocabulary_sha256")))
            authorize((plan,), raw["grants"])
            # Real Inference checks the ordered commitments, schedule, limits and raw profiles.
            entries = tuple(Original(**entry) for entry in raw["entries"])
            Inference(plan, entries, tuple(raw["profiles"]))
            require(all(e.cdn_md5 is None for e in entries))
            if self.role == "tag":
                require(limits["search_inputs_sha256"] is None
                        and plan.profiles_sha256 == first["plan"]["profiles_sha256"])
                for entry in entries:
                    require(entry.image_sha256 not in images and entry.ref not in refs)
                    images.add(entry.image_sha256)
                    refs.add(entry.ref)
            else:
                # The independent full-set pin is provisioned by Manager, never inferred
                # from a caller-selected subset or used as a substitute for live approval.
                require(len(entries) >= 100 and digest(plan.inputs) == limits["search_inputs_sha256"])
                require(not self.plans or plan.inputs == self.plans[0].inputs)
                current = {digest(profile) for profile in raw["profiles"]}
                require(len(current) == len(raw["profiles"]) and variants.isdisjoint(current))
                variants.update(current)
            self.plans.append(plan)
        self.workspace = Memory(**first["workspace"])
        require(self.workspace.ram and self.workspace.vram)
        self.pin = resources_pin(self.role, self.slots, limits, preview=preview)
        self.owner = None
        self._preview = None
        if preview is not None:
            from .cuda_preview import PreviewBinding

            require(self.role == "search" and type(preview) is PreviewBinding)
            self._preview = preview.bind_final(self.plans, self.slots, limits, config["control_key"])

    def check_request(self, request, ids, index):
        limits = self.limits
        fields = {"profile", "role", "action", "sequence", "nonce", "binding", "slots", "runtime",
                  "expires", "until", "deadline", "image", "memory", "resources", "environment",
                  "ram", "vram", "disk", "node", "slot"}
        if request["action"] == "deliver":
            fields.update(("launch", "rental"))
            require(digest(request["rental"]) == digest(self.binding))
            approved = launch_manifest(self.role, limits, self.pin, digest(ids), self.key_hash)
            require(request["launch"] == digest(approved))
        require(set(request) == fields and request["profile"] == PROFILE and request["resources"] == self.pin)
        require(all(type(request[k]) is type(limits[k]) and request[k] == limits[k]
                    for k in ("image", "memory", "environment", "ram", "vram", "disk", "node")))
        require(type(request["sequence"]) is int and type(request["deadline"]) is int
                and type(request["expires"]) in (int, float) and math.isfinite(request["expires"])
                and request["expires"] <= request["deadline"])
        until = limits["untils"][index] if request["action"] == "activate" else 0
        require(type(request["until"]) is int and request["until"] == until
                and (not until or request["expires"] <= until))

    def facts(self):
        from .cuda_service import available_memory
        from .lifecycle import memory_limit
        from .runtime import observe_environment

        slot = self.slots[0]
        volume = Path(slot["volume"])
        env = observe_environment(slot["ssh_user"], slot["host_pin"], volume)
        free = available_memory()
        free.admit(self.workspace)
        require(free.vram >= self.limits["vram"])
        return dict(resources_sha256=self.pin, node=env.node, environment=env.commitment,
                    memory=memory_limit(), free_ram=free.ram, free_vram=free.vram,
                    free_disk=shutil.disk_usage(volume).free)

    def warm(self):
        from .resident_models import ResidentModels

        require(self.owner is None)
        self.owner = ResidentModels(role=self.role, device="cuda", max_entries=self.limits["max_entries"],
                                    max_bytes=self.limits["max_bytes"])
        return READY

    def app(self, index, plan):
        from . import cuda_service

        require(self.owner is not None and type(index) is int and 0 <= index < len(self.plans)
                and plan == self.plans[index])
        # Physical /models containment (symlinks, resolved escapes)
        # before build_app reads any model/metadata/revision file.
        _check_models_physical(self.slots[index]["settings"])
        journal = Path("/state") / plan.sha256 / "jobs.sqlite"
        if self._preview is not None and index == len(self.plans) - 1:
            return cuda_service.build_app(self.slots[index], journal, resident=self.owner,
                                          preview=self._preview)
        return cuda_service.build_app(self.slots[index], journal, resident=self.owner)

    def require_idle(self):
        require(self.owner is not None and not self.owner.snapshot()["active"])

    def revoke_preview(self):
        if self._preview is not None:
            self._preview.approval.revoke()

    def close(self):
        self.revoke_preview()
        if self.owner is not None:
            self.require_idle()
            self.owner.close()
            require(self.owner.snapshot()["closed"])
            self.owner = None
