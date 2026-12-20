"""Content-addressed pins for the external CUDA producer."""
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

from .artifact_store import StoreError, canonical_bytes, check_id, sha256


def require(condition, reason):
    if not condition:
        raise StoreError(reason)


def producer_inference(inference, local, producer):
    """Keep local resource verification separate from the lookup-only CUDA specs."""
    data = deepcopy(inference)
    for name, spec, identity in [
        ("full", data["wd"], local["wd"]),
        *((s["name"], s["model"], i) for s, i in zip(data["sources"], local["sources"], strict=True)),
    ]:
        pin = producer[name]
        require(identity and pin["compute"] == {"device": "cuda"}
                and dict(identity, compute=pin["compute"], engines=pin["engines"]) == pin,
                "producer resource mismatch")
        # No local file bindings or loader fallback in the lookup specification.
        spec.pop("files", None)
        spec.update(identity=deepcopy(pin), compute=dict(pin["compute"]))
    return data


class StageView:
    """Only indexed, verified stages; no latest lookup and no inference writes."""
    def __init__(self, store, pins):
        self._store = store
        self._pins = dict(pins)
        self._allowed = frozenset(self._pins.values())

    def load(self, ref):
        require(ref in self._allowed, "unbound stage")
        record = self._store.load(check_id(ref))
        require(self._pins.get(record["computation_key"]) == ref and not record["dependencies"]
                and not record["blobs"] and record["stage"] in ("wd_full", "wd_crop", "yolo_geometry"),
                "invalid stage binding")
        return record

    def lookup(self, key):
        ref = self._pins.get(key)
        if not ref:
            return dict(computation_key=key, status="missing", reason="outside_producer_snapshot")
        self.load(ref)
        return dict(computation_key=key, status="reused", reason="producer_snapshot", artifact_id=ref)


def content_id(record):
    return sha256(canonical_bytes({k: record[k] for k in
                                  ("stage", "computation_key", "dependencies", "blobs", "payload")}))


def crop_edges(frame, metadata):
    """Keep every use of a pixel key, including repeats across sources/regions."""
    for source, (geometry, rows) in metadata.items():
        for index, row, view, key in rows:
            require(row["region_id"] == index, "wrong crop region")
            yield key, (frame, source, geometry, index, view["fingerprint"])


def parent_index(edges):
    return {key: [list(edge) for edge in sorted(uses)] for key, uses in edges.items()}


def check_parents(data, view, kinds):
    crops = {k for k, kind in kinds.items() if kind == "wd_crop"}
    require(set(data["parents"]) == crops, "broken crop dependency")
    expected = {}
    for geometry, binding in data["geometry"].items():
        require(kinds.get(geometry) == "yolo_geometry" and binding["frame"] in data["frames"]
                and binding["source"] in ("face", "person"), "wrong geometry binding")
        rows = view.load(data["stages"][geometry])["payload"]["regions"]
        require(len(binding["regions"]) == len(rows), "wrong geometry region count")
        for index, (row, uses) in enumerate(zip(rows, binding["regions"], strict=True)):
            require(row["region_id"] == index and uses, "wrong geometry index")
            for fingerprint, key in uses.items():
                check_id(fingerprint)
                check_id(key)
                # Partial snapshots can contain geometry before any scores.
                if key in data["stages"]:
                    require(key in crops, "not a crop")
                    expected.setdefault(key, set()).add(
                        (binding["frame"], binding["source"], geometry, index, fingerprint))
    require(set(data["geometry"]) == {k for k, kind in kinds.items() if kind == "yolo_geometry"}
            and canonical_bytes(data["parents"]) == canonical_bytes(parent_index(expected)),
            "broken crop dependency")


_checking = ContextVar("checking_import", default=None)


@contextmanager
def checking_import(ref):
    """Individual imports may be opened only by the operator's parity verifier."""
    token = _checking.set(check_id(ref))
    try:
        yield
    finally:
        _checking.reset(token)


def _combined(store, data, verify):
    from audit.remote_package import batch_range, regular
    for field in ("campaign", "split", "search"):
        check_id(data[field])
    total, width = data["total"], data["width"]
    batch_range(dict(total=total, width=width, attempt=1, index=0))
    require(len(data["portions"]) == (total+width-1)//width, "incomplete campaign")
    merged = dict(data, frames=[], stages={}, origins={}, geometry={}, parents={})
    for index, item in enumerate(data["portions"]):
        check_id(item["acceptance"])
        proof = json.loads(regular(store.root / "local-verification" / check_id(item["ref"])).read_bytes())
        require(all(proof[k] == data[k] for k in ("split", "campaign", "total", "width"))
                and all(proof[k] == item[k] for k in ("acceptance", "verified", "ref"))
                and merged.setdefault("versions", proof["versions"]) == proof["versions"],
                "changed verification")
        part = snapshot(store, item["ref"], verify=verify, _part=True)
        require(part["batch"] == dict(total=total, width=width, index=index,
                                      attempt=part["batch"]["attempt"])
                and part["repeat"] and part["repeat"] == item["verified"]
                and part["campaign"] == data["campaign"] and part["search"] == data["search"],
                "mixed campaign")
        for field in ("producer", "vocabulary"):
            require(merged.setdefault(field, part[field]) == part[field], "mixed producers")
        merged["frames"].extend(part["frames"])
        for key, ref in part["stages"].items():
            require(merged["stages"].setdefault(key, ref) == ref, "conflicting stage")
            merged["origins"].setdefault(key, part["origins"][key])
        for key, edges in part["parents"].items():
            merged["parents"].setdefault(key, []).extend(edges)
        require(merged["geometry"].keys().isdisjoint(part["geometry"]), "duplicate geometry")
        merged["geometry"].update(part["geometry"])
    require(len(set(merged["frames"])) == len(merged["frames"]) == total, "duplicate frame")
    merged["parents"] = {k: sorted(v) for k, v in merged["parents"].items()}
    if verify:
        view = StageView(store, merged["stages"])
        check_parents(merged, view, {k: view.load(v)["stage"] for k, v in merged["stages"].items()})
    return merged


def snapshot(store, ref, *, verify=False, _part=False):
    raw = store.get_blob(check_id(ref))
    receipt = store.root / "import-receipts" / ref
    require(not receipt.parent.is_symlink() and not receipt.is_symlink() and receipt.is_file()
            and receipt.read_bytes() == raw and sha256(raw) == ref, "missing or changed import receipt")
    data = json.loads(raw)
    if _part:
        require(data["schema"] == "remote-search-stages-v1", "expected a portion")
    if data["schema"] == "verified-search-v1":
        return _combined(store, data, verify)
    stages = data["stages"]
    if data["schema"] == "remote-search-stages-v1":
        from audit.remote_package import batch_range
        count = len(batch_range(data["batch"]))
        for field in ("campaign", "package", "journal"):
            check_id(data[field])
        repeat = data["repeat"]
        if repeat is not None:
            require(repeat["approval"] == data["approval"] and type(repeat["count"]) is int
                    and repeat["count"] == 6 * count and check_id(repeat["cells_sha256"]),
                    "invalid repeat")
    else:
        require(data["schema"] == "remote-stages-v2" and "batch" not in data, "invalid producer snapshot")
        count = 4
    require(isinstance(stages, dict)
            and len(data["frames"]) == count and len(set(data["frames"])) == count
            and set(stages) == set(data["origins"])
            and set(data["producer"]) == {"full", "person", "face"}, "invalid producer snapshot")
    for key in (*data["frames"], data["search"], data["approval"], data["vocabulary"],
                *stages, *stages.values(), *data["origins"].values()):
        check_id(key)
    require(data["producer"]["full"]["files"]["selected_tags.csv"] == data["vocabulary"],
            "changed producer vocabulary")
    if verify:
        view = StageView(store, stages)
        kinds = {key: view.load(value)["stage"] for key, value in stages.items()}
        check_parents(data, view, kinds)
    return data


def bound_versions(local, ref, workspace):
    """Keep local version components intact and namespace repeats by immutable pins."""
    root = Path(workspace)
    files = ("Scripts/remote_snapshot.py", "Scripts/optimizer_versions.py",
             "Scripts/persistent_evidence.py", "Scripts/optimizer_parity.py", "Scripts/tag_names.py",
             "Scripts/tag_postprocessing.py", "Scripts/tag_recipes.py", "Scripts/custom_rules.py",
             "comfy_custom_rules.py", "comfy_config.py", "comfy_cascade_tags.py")
    pins = {name: sha256((root / name).read_bytes()) for name in files}
    return dict(local, code=dict(local=local["code"], remote_snapshot=check_id(ref), filter=pins))


def local_versions(versions):
    code = versions["code"]
    if isinstance(code, dict) and "remote_snapshot" in code:
        return dict(versions, code=code["local"])
    return versions


def campaign_versions(versions):
    """Compare local filters across refs without erasing any other version component."""
    code = dict(versions["code"])
    check_id(code.pop("remote_snapshot"))
    root = Path(__file__).resolve().parents[1]
    return sha256(canonical_bytes([dict(versions, code=code),
                                   *[sha256((root / "audit" / name).read_bytes()) for name in
                                     ("cohort_search_replay.py", "danbooru_cohort_scorer.py")]]))


class ReplayStore(StageView):
    """Read-only inference pins plus the stock calculator's local evidence sink."""
    def __init__(self, store, data):
        require(data.get("schema") != "remote-search-stages-v1" or data.get("repeat"),
                "incomplete search batch")
        if data.get("schema") == "remote-search-stages-v1":
            require(_checking.get() == sha256(canonical_bytes(data)), "unverified search batch")
        super().__init__(store, data["stages"])
        self.root, self.dataset_root = store.root, store.dataset_root
        self._evidence = set()

    def put_blob(self, raw):
        return self._store.put_blob(raw)

    def claim(self, key):
        require(key not in self._pins, "read-only inference")
        claim = self._store.claim(key)
        if claim["status"] == "claimed":
            self._evidence.add(key)
        elif claim["status"] == "reused":
            require(self._store.load(claim["artifact_id"])["stage"] == "evidence", "wrong evidence")
        return claim

    def publish(self, claim, stage, payload, *, dependencies, **kwargs):
        require(stage == "evidence" and claim["computation_key"] in self._evidence
                and set(dependencies) <= self._allowed, "only derived evidence may be published")
        return self._store.publish(claim, stage, payload, dependencies=dependencies, **kwargs)
