"""Import individual cuda.jsonl publications, never the producer's database."""
import csv
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re
import stat

from audit.remote_package import LIMITS, WD, YOLO, canonical, regular, operation, campaign, COHORT_OPERATION
from Scripts.artifact_store import ArtifactStore, StoreError, atomic_write, canonical_bytes, check_id, sha256
from Scripts.inference_plan import FileDigestCache, file_digest, model_identity
from Scripts.remote_snapshot import StageView, content_id, crop_edges, parent_index, producer_inference, require
from manager.locking import locked


MAX_RECORD = 4 << 20
MAX_LOG = 2 << 20


def bounded(path, limit):
    path = regular(path)
    with path.open("rb") as stream:
        require(os.path.samestat(os.fstat(stream.fileno()), regular(path).stat()), "linked input")
        raw = stream.read(limit + 1)
    require(0 < len(raw) <= limit, "invalid input size")
    return raw


def dictionary(path):
    groups = {"0": "general", "4": "character", "9": "ratings"}
    with regular(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [(groups[r["category"]], r["name"]) for r in csv.DictReader(stream)]
    require(rows and all(n for _, n in rows) and len({n for _, n in rows}) == len(rows),
            "invalid vocabulary")
    return rows


def raw_scores(payload, labels):
    require(set(payload) == {"general", "character", "ratings"}
            and all(type(group) is dict for group in payload.values())
            and sum(map(len, payload.values())) == len(labels), "incomplete raw_scores")
    values = []
    for group, name in labels:
        value = payload[group].get(name)
        require(type(value) in (float, int) and 0 <= value <= 1 and math.isfinite(value),
                "invalid raw_scores")
        values.append(value)
    return values


def geometry(payload, size, source, limit):
    require(set(payload) == {"regions"} and type(payload["regions"]) is list
            and len(payload["regions"]) <= limit, "invalid region list")
    for index, row in enumerate(payload["regions"]):
        require(set(row) == {"region_id", "bbox", "confidence", "class_id"}
                and type(row["region_id"]) is int and row["region_id"] == index
                and type(row["class_id"]) is int and row["class_id"] >= 0
                and (source["classes"] is None or row["class_id"] in source["classes"])
                and type(row["confidence"]) in (int, float)
                and source["confidence"] <= row["confidence"] <= 1, "invalid YOLO row or mask")
        box = row["bbox"]
        require(type(box) is list and len(box) == 4 and all(type(v) is int for v in box)
                and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1],
                "invalid geometry")


def events(raw, approval, expected):
    require(len(raw) <= MAX_LOG, "journal too large")
    # Ignore only an unfinished tail from a still running producer.
    lines = raw.split(b"\n")[:-1]
    if not lines:
        return
    head = json.loads(lines[0])
    require(head["event"] == "consumed" and head["digest"] == approval
            and sha256(canonical(head["permit"])) == approval, "wrong journal")
    limits = head["permit"]["limits"]
    require(set(limits) == set(LIMITS) and all(type(v) is int and 0 < v <= LIMITS[k]
                                                for k, v in limits.items()), "invalid producer limits")
    reserved, pending, actual = set(), [], {}
    loads = crops = warmups = 0
    for pos, line in enumerate(lines[1:], 1):
        row = json.loads(line)
        if row["event"] == "reserved":
            keys = [check_id(k) for k in row["keys"]]
            require(not pending and keys and len(keys) == len(set(keys)) and reserved.isdisjoint(keys)
                    and all(k in expected for k in keys)
                    and len({expected[k]["model_key"] for k in keys}) == 1, "invalid reservation")
            loader = "yolo" if expected[keys[0]]["stage"] == "yolo_geometry" else "wd"
            loads += 1
            warmups += int(loader == "yolo")
            crops += sum(expected[k]["stage"] == "wd_crop" for k in keys)
            reserved.update(keys)
            calls = loads + warmups + len(reserved)
            counts = dict(calls=calls, loads=loads, warmups=warmups, crops=crops)
            require(all(type(row.get(k)) is int and row[k] == v for k, v in counts.items())
                    and calls <= limits["max_model_calls"] and loads <= limits["max_model_loads"]
                    and crops <= limits["max_crops"], "invalid reservation counters")
            pending = keys.copy()
            operations = [loader + "_load"] + (["yolo_warmup"] if loader == "yolo" else [])
        elif row["event"] == "published":
            key = check_id(row["key"])
            require(pending and pending.pop(0) == key, "unreserved publication")
            for operation in operations + [loader + "_inference"]:
                actual[operation] = actual.get(operation, 0) + 1
            operations.clear()
            require(canonical(row.get("actual")) == canonical(actual), "invalid execution counters")
            yield key, check_id(row["artifact_id"])
        else:
            require(row["event"] in ("complete", "stopped") and pos == len(lines)-1, "invalid journal")
            terminal = row.get("actual")
            allowed = [dict(actual)]
            if pending:
                for op in operations + [loader + "_inference"]:
                    allowed.append(dict(allowed[-1], **{op: allowed[-1].get(op, 0) + 1}))
            require(any(canonical(terminal) == canonical(value) for value in allowed),
                    "invalid terminal counters")
            if row["event"] == "complete":
                require(not pending and reserved == set(expected), "incomplete journal")
            return


def _record(raw, ref, key):
    require(0 < len(raw) <= MAX_RECORD and sha256(raw) == check_id(ref), "invalid artifact hash or size")
    row = json.loads(raw)
    require(canonical_bytes(row) == raw and set(row) == {
        "schema_version", "computation_key", "stage", "run_id", "generation",
        "publication_id", "dependencies", "blobs", "payload"}
        and type(row["schema_version"]) is int and row["schema_version"] == 1
        and type(row["generation"]) is int and row["generation"] > 0
        and re.fullmatch("[a-f0-9]{32}", row["publication_id"])
        and isinstance(row["run_id"], str) and 0 < len(row["run_id"]) <= 128
        and row["computation_key"] == check_id(key) and type(row["payload"]) is dict
        and row["dependencies"] == [] and row["blobs"] == {}, "invalid stage or dependencies")
    return row


class ImportSession:
    def __init__(self, store, bundle, permit, approval):
        from Scripts.optimizer_executor import CandidateExecutor
        self.store, self.bundle = store, Path(bundle)
        self.approval = check_id(approval)
        require(sha256(canonical(permit)) == approval
                and permit["device"] == "cuda", "unapproved producer")
        raw = bounded(self.bundle / "plan.json", MAX_RECORD)
        require(sha256(raw) == permit["package_sha256"], "wrong local package")
        plan = self.plan = json.loads(raw)
        require(permit["operation"] == operation(plan) and plan["device"] == "cuda"
                and set(plan["profiles"]) == set("ABCDEF") and plan["limits"] == permit["limits"],
                "wrong plan")
        self.cohort = permit["operation"] == COHORT_OPERATION
        self.repeat = None
        if self.cohort:
            require(permit.get("campaign_sha256") == campaign(plan)
                    and "previous_journal_sha256" not in permit and raw == canonical(plan),
                    "wrong campaign")
        for name, info in plan["files"].items():
            require(re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", name) and not set(name.split("/")) & {".", ".."},
                    "invalid package path")
            path = regular(self.bundle / name)
            require(path.stat().st_size == info["bytes"] and file_digest(path) == info["sha256"],
                    "package changed")
        packages = permit["environment"]["packages"]
        transformers = permit["environment"].get("transformers", False)
        require(transformers is None or (isinstance(transformers, str)
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}", transformers)),
                "missing or invalid producer transformers version")
        engines = dict(torch=packages["torch"], timm=packages["timm"], ultralytics=packages["ultralytics"],
                       Pillow=packages["pillow"], transformers=transformers)
        models = self.bundle / "models"
        self.labels = dictionary(models / "wd/selected_tags.csv")
        executor = CandidateExecutor(store, device="cuda", wd_models={WD: models / "wd"},
                                     yolo_models={n: models / n for n in YOLO.values()})
        cache = FileDigestCache()
        try:
            _, variants = executor._series_inputs(plan["profiles"], cache)
        finally:
            cache.close()
        self.inferences, self.producer = [], {}
        for meta in variants.values():
            require(not meta["issues"], "unavailable local model metadata")
            anchor, spec = meta["anchor"], meta["inference"]
            names = ["full"] + [s["name"] for s in spec["sources"]]
            for name, identity in zip(names, [anchor["wd"], *anchor["sources"]], strict=True):
                pin = dict(identity, engines=engines)
                require(self.producer.setdefault(name, pin) == pin, "inconsistent model")
            self.inferences.append(producer_inference(spec, anchor, self.producer))
        self.pins, self.origins, self.parents, self.expected = {}, {}, {}, {}
        self.geometry = {}
        self._prefix = b""
        self.quarantine = store.root / "quarantine" / approval
        self.quarantine.mkdir(parents=True, exist_ok=True)
        if self.cohort:
            with locked(self.quarantine / "journal.lock"):
                self._prefix = self._saved_prefix()
        self._discover()
        require({k: v["model_key"] for k, v in self.expected.items()} == permit["initial_keys"],
                "producer keys differ from local reconstruction")

    def _discover(self, frame_id=None):
        from Scripts.workflow_api import normalized_image, runtime_module
        runtime = runtime_module()
        view = StageView(self.store, self.pins)
        for frame in self.plan["frames"]:
            name = frame["id"]
            if frame_id and name != frame_id:
                continue
            require(re.fullmatch(r"[a-f0-9]{64}\.[a-z0-9]+", name), "unsafe frame")
            path = regular(self.bundle / "inputs" / name)
            require(file_digest(path) == frame["image_sha256"], "wrong input")
            with normalized_image(path) as image:
                for spec in self.inferences:
                    calc = runtime.PersistentCalculator(view, spec)
                    try:
                        stages, metadata, _ = calc._stages(image)
                        for source_name, (geometry_key, rows) in metadata.items():
                            self.geometry.setdefault(geometry_key, dict(
                                frame=frame["image_sha256"], source=source_name, regions=[{} for _ in rows]))
                        for stage in stages:
                            loader = "yolo" if stage.stage == "yolo_geometry" else "wd"
                            model = dict(loader=loader, identity=model_identity(stage.model))
                            source = next((s for s in calc.inference["sources"] if s["name"] == stage.source), None)
                            self.expected.setdefault(stage.key, dict(
                                stage=stage.stage, size=image.size, frame=name, source=source,
                                model_key=sha256(canonical_bytes(model)), uses=set()))
                        for key, edge in crop_edges(frame["image_sha256"], metadata):
                            _, _, geometry_key, index, fingerprint = edge
                            uses = self.geometry[geometry_key]["regions"][index]
                            require(uses.setdefault(fingerprint, key) == key, "conflicting crop")
                            self.expected[key]["uses"].add(edge)
                    finally:
                        for crop in calc.crops.values():
                            crop.close()
                        calc.close()

    def _accept(self, key, ref, raw, *, existing=None):
        check_id(key)
        check_id(ref)
        require(0 < len(raw) <= MAX_RECORD, "invalid record size")
        # Never construct a local filename from a remote path.
        if existing is None:
            atomic_write(self.quarantine / sha256(raw), raw)
        row = _record(raw, ref, key)
        expected = self.expected.get(key)
        require(expected and expected["stage"] == row["stage"], "unplanned stage or crop pixels")
        payload = row["payload"]
        if row["stage"] == "yolo_geometry":
            geometry(payload, expected["size"], expected["source"], self.plan["limits"]["max_crops"])
        else:
            raw_scores(payload, self.labels)
        if row["stage"] == "wd_crop":
            require(expected["uses"], "unbound crop")
        for _, _, parent, _, _ in expected["uses"]:
            require(parent in self.pins, "missing crop geometry")
            StageView(self.store, self.pins).lookup(parent)
        if existing is not None:
            local = existing[key]
        elif key in self.pins:
            local = self.pins[key]
        else:
            claim = self.store.claim(key)
            if claim["status"] == "claimed":
                try:
                    local = self.store.publish(claim, row["stage"], payload, run_id=self.approval)
                except BaseException:
                    self.store.release_owned(claim["owner"], [key])
                    raise
            else:
                require(claim["status"] == "reused", "active local claim")
                local = claim["artifact_id"]
        require(content_id(self.store.load(local)) == content_id(row), "conflicting stage in quarantine")
        fresh = key not in self.pins
        self.pins[key] = local
        origin = self.origins.setdefault(key, ref)
        require(not self.cohort or origin == ref, "rewritten publication")
        if expected["uses"]:
            self.parents[key] = expected["uses"]
        if fresh and row["stage"] == "yolo_geometry":
            self._discover(expected["frame"])
        return local

    @property
    def journal_sha256(self):
        return sha256(self._prefix)

    def _body(self):
        extra = {}
        if self.cohort:
            extra = dict(batch=self.plan["batch"], campaign=campaign(self.plan),
                         package=sha256(canonical(self.plan)), journal=self.journal_sha256,
                         repeat=self.repeat)
        return canonical_bytes(dict(
            schema="remote-search-stages-v1" if self.cohort else "remote-stages-v2",
            approval=self.approval, producer=self.producer, **extra,
            search=self.plan["snapshot_sha256"], frames=[f["image_sha256"] for f in self.plan["frames"]],
            stages=self.pins, origins=self.origins, parents=parent_index(self.parents), geometry=self.geometry,
            vocabulary=self.plan["files"]["models/wd/selected_tags.csv"]["sha256"]))

    def snapshot(self):
        body = self._body()
        ref = self.store.put_blob(body)
        receipts = self.store.root / "import-receipts"
        receipts.mkdir(exist_ok=True, mode=0o700)
        atomic_write(receipts / ref, body)
        return ref

    def _saved_prefix(self):
        saved = self.quarantine / "cuda.jsonl"
        if not saved.exists():
            return b""
        raw = bounded(saved, MAX_LOG)
        require(raw.endswith(b"\n"), "incomplete saved journal")
        return raw

    def _writer(self):
        # Fail fast rather than blocking an event loop while another poll awaits I/O.
        return locked(self.quarantine / "import.lock") if self.cohort else nullcontext()

    def _check_prefix(self, log):
        require(log.startswith(self._prefix), "rewritten journal")
        if self.cohort:
            saved = self._saved_prefix()
            require(saved.startswith(self._prefix) and log.startswith(saved), "rewritten saved journal")

    def _finish_poll(self, log, *, save=True):
        if not self.cohort:
            return
        with locked(self.quarantine / "journal.lock"):
            self._check_prefix(log)
            self._commit_prefix(log, save)

    def _commit_prefix(self, log, save):
        prefix = log[:log.rfind(b"\n")+1]
        terminal = json.loads(prefix.splitlines()[-1]) if prefix else {}
        repeat = None
        if terminal.get("event") in ("complete", "stopped"):
            require(log == prefix, "trailing journal bytes")
        if terminal.get("event") == "complete":
            repeat = terminal.get("repeat")
            require(type(repeat) is dict and set(repeat) == {"count", "approval", "cells_sha256"}
                    and repeat["approval"] == self.approval and type(repeat["count"]) is int
                    and repeat["count"] == 6 * len(self.plan["frames"])
                    and check_id(repeat["cells_sha256"]) and self.pins.keys() == self.expected.keys(),
                    "missing or invalid batch repeat")
        if save and prefix:
            atomic_write(self.quarantine / "cuda.jsonl", prefix)
        self._prefix = prefix
        self.repeat = repeat

    def restore(self, ref):
        """Validate a saved batch without consulting latest or making new inference claims."""
        from Scripts.remote_snapshot import snapshot
        require(self.cohort and not self.pins, "fresh batch session required")
        data = snapshot(self.store, ref, verify=True)
        log = bounded(self.quarantine / "cuda.jsonl", MAX_LOG)
        require(data.get("repeat") and data["approval"] == self.approval
                and data["journal"] == sha256(log), "wrong saved batch")
        for key, origin in events(log, self.approval, self.expected):
            require(data["origins"][key] == origin, "wrong origin")
            self._accept(key, origin, bounded(self.quarantine / origin, MAX_RECORD),
                         existing=data["stages"])
        self._finish_poll(log, save=False)
        require(sha256(self._body()) == ref, "different reconstructed receipt")

    def verify_repeat(self, ref):
        """Operator-side verification on the local, pinned import only."""
        from Scripts.optimizer_executor import CandidateExecutor
        from audit.remote_cuda import repeat_digest
        from Scripts.remote_snapshot import checking_import, snapshot
        require(self.cohort and self.repeat and ref == sha256(self._body()), "unfinished batch")
        data = snapshot(self.store, ref, verify=True)
        require(bounded(self.quarantine / "cuda.jsonl", MAX_LOG) == self._prefix, "changed journal")
        models = self.bundle / "models"
        local = ArtifactStore(self.bundle / "inputs", self.store.root)
        def blocked(*args, **kwargs):
            raise RuntimeError("inference forbidden")
        with checking_import(ref):
            executor = CandidateExecutor(local, remote_snapshot=ref, wd_models={WD: models / "wd"},
                                         yolo_models={n: models / n for n in YOLO.values()},
                                         hooks=dict.fromkeys(("wd", "yolo", "sam"), blocked))
            result = executor.run_series(self.plan["profiles"], self.plan["frames"], mode="reuse_only",
                                         low_ram={"group_runner": blocked})
        require(repeat_digest(result, self.plan, data["stages"], self.approval) == self.repeat,
                "batch parity mismatch")
        return self.repeat.copy()

    def ingest(self, results):
        """Offline replay of a quarantined or synthetic tree, without opening its index."""
        with self._writer():
            return self._ingest(results)

    def _ingest(self, results):
        results = Path(results)
        log = bounded(results / "cuda.jsonl", MAX_LOG)
        if self.cohort:
            self._check_prefix(log)
        for key, ref in events(log, self.approval, self.expected):
            raw = bounded(results / "results/objects" / ref / "data", MAX_RECORD)
            self._accept(key, ref, raw)
        self._finish_poll(log)
        return self.snapshot()

    async def pull(self, sftp):
        """One incremental poll over the already pinned SSH session."""
        with self._writer():
            return await self._pull(sftp)

    async def _pull(self, sftp):
        root = "wdv3-" + sha256(canonical(self.plan))

        async def read(parts, limit):
            path = root
            for part in (*parts, None):
                attrs = await sftp.lstat(path)
                require((stat.S_ISDIR if part else stat.S_ISREG)(attrs.permissions), "linked remote input")
                if part:
                    path += "/" + part
            require(attrs.size <= limit, "remote input too large")
            async with sftp.open(path, "rb") as stream:
                raw = await stream.read(limit + 1)
            require(len(raw) <= limit, "remote input too large")
            return raw

        log = await read(("cuda.jsonl",), MAX_LOG)
        self._check_prefix(log)
        if not self.cohort:
            self._prefix = log[:log.rfind(b"\n")+1]
            atomic_write(self.quarantine / "cuda.jsonl", log)
        for key, ref in events(log, self.approval, self.expected):
            require(self.origins.get(key, ref) == ref, "rewritten publication")
            if self.origins.get(key) != ref:
                saved = self.quarantine / ref
                raw = (bounded(saved, MAX_RECORD) if self.cohort and saved.exists() else
                       await read(("results", "objects", ref, "data"), MAX_RECORD))
                self._accept(key, ref, raw)
        self._finish_poll(log)
        return self.snapshot()
