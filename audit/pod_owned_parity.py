"""Offline operator check of two ordinary tag imports, never a launch or admission.

Before dispatch, retain freeze(...) independently with the approved Inference
plans. After import use the receipt digests from Manager's archive_transfer
ledger (not hashes learned from the files under review). Job IDs are assigned
by the servers after submission. Host ownership and timing provenance require
operator review; matching archives alone cannot establish either.
"""

import math
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

from manager.optimizer_contract import validate_profile
from manager.pod_archive import _file_pin, _load, _pinned, _receipts
from manager.pod_archive_check import dictionary, probability
from manager.pod_archive_parity import manual_expectations, manual_item
from Scripts.low_ram_monitor import LowRamMonitor
from Scripts.tagger_catalog import WD_ALIASES
from wdv3_server.archive_stream import V2, Reader, exact, locations
from wdv3_server.contract import digest, is_hex, require
from wdv3_server.inference import Inference
from wdv3_server.manifest import MIB, RESERVE

ENGINES = frozenset(("torch", "timm", "ultralytics", "transformers", "Pillow"))


@dataclass(frozen=True)
class Run:
    spec: Inference
    device: str
    journal: str
    engines: dict[str, str | None]  # independently inventoried before dispatch


@dataclass(frozen=True)
class Import:
    directory: Path
    receipt_sha256: str
    job: str
    manager_seconds: float | None = None
    server_seconds: float | None = None


@dataclass(frozen=True)
class Pins:
    local: str
    remote: str
    atol: float
    engine_differences: tuple[str, ...]


def _pin(run, side, atol, differences):
    spec = run.spec
    spec.__post_init__()
    plan = spec.plan
    require(plan.role == "tag" and run.device in ("cpu", "cuda") and is_hex(run.journal))
    require(type(run.engines) is dict and run.engines.keys() == ENGINES)
    for version in run.engines.values():
        require(version is None or (type(version) is str and version.strip()))
    profile = validate_profile(spec.profiles[0])
    require(
        profile["tagger"]["labels_sha256"] == plan.vocabulary_sha256
        and is_hex(profile["tagger"]["weights_sha256"], 64)
    )
    for detector in profile["detectors"]:
        if detector["enabled"]:
            require(detector["kind"] == "yolo" and is_hex(detector["model_sha256"], 64))
    return digest(
        {
            "schema": V2,
            "side": side,
            "plan": plan.sha256,
            "device": run.device,
            "journal": run.journal,
            "engines": run.engines,
            "engine_differences": differences,
            "result_schema": 1,
            "sam_model": None,
            "postprocessing": "absent",
            "atol": atol,
        }
    )


def freeze(local, remote, *, atol=None, engine_differences=()):
    """Only listed package versions may differ; both exact inventories are pinned."""
    if atol is None:
        require(local.device == remote.device == "cpu")
        atol = 0.0
    require(type(atol) in (int, float) and 0 <= atol <= 1e-4 and math.isfinite(atol))
    atol = float(atol)
    require(type(engine_differences) is tuple and set(engine_differences) <= ENGINES)
    pins = Pins(
        _pin(local, "local", atol, engine_differences),
        _pin(remote, "remote", atol, engine_differences),
        atol,
        engine_differences,
    )
    require(set(engine_differences) == {k for k in ENGINES if local.engines[k] != remote.engines[k]})
    left, right = local.spec, remote.spec
    require(
        left.plan.session_id != right.plan.session_id
        and local.journal != remote.journal
        and left.plan.profiles_sha256 == right.plan.profiles_sha256
    )
    for a, b in zip(left.entries, right.entries, strict=True):
        require(dict(asdict(a), ref=b.ref) == asdict(b))
    return pins


def _manual_budget(path, identity, run, link, memory):
    """Keep a conservative per-frame reserve during streaming Manager validation.

    Manager now streams views and derives manual expectations from settings.
    Still charge every filtered tag occurrence, including repeats across crops.
    Keep only the largest frame estimate and bind this pass to the same bytes.
    """
    peak = 0
    with _pinned(path, identity) as stream:
        reader = Reader(stream, memory)
        reader.section("header")
        for index in range(len(run.spec.entries)):
            row = reader.frame(index, 0)
            # Retain headroom for view data, Unicode keys, rule matching
            # and the pinned prefix list even though views are read in turn.
            needed = MIB + 32 * reader.last_size
            needed += 1024 * len(row["result"]["settings"]["options"].get("prefix_tags", ""))
            for _ in locations(row):
                pair = reader.section("scores")
                filtered = pair[3]
                needed += 4096 + sum(
                    1024 + 16 * len(tag)
                    for category in ("general", "character")
                    for tag in filtered[category]
                )
                memory(needed)
                del pair, filtered
                reader.section("local")
            for decision in reader.decisions():
                del decision
            peak = max(peak, needed)
            del row
        reader.section("end")
        require(not stream.read(1) and reader.file_hash.hexdigest() == link["sha256"])
    return peak


def _validate(run, saved, labels, memory):
    path = saved.directory
    plan = run.spec.plan
    require(
        path.name == plan.sha256
        and path.is_dir()
        and not path.is_symlink()
        and not (path / "receipt.pending").exists()
    )
    receipt = _load(path / "receipt.json")
    require(digest(receipt) == saved.receipt_sha256 and is_hex(saved.job) and is_hex(receipt["pin"], 64))
    link = receipt["link"]
    identity = _file_pin((path / "archive.jsonl").lstat())
    exact(link, {"archive": plan.sha256, "schema": V2, "sha256": link["sha256"], "size": identity[2]})
    for key in ("traffic", "reserved_cost"):
        require(type(receipt[key]) is int and receipt[key] > 0)
    # Rebuild all range boundaries and hashes with the streaming Manager
    # validator, including its on-disk parity sort, tail counters and EOF.
    extra = _manual_budget(path / "archive.jsonl", identity, run, link, memory)

    def guarded(size):
        memory(extra + size)

    expected = _receipts(
        path, run.spec, labels, None, lambda: guarded(0), guarded, receipt["pin"], link, None, identity
    )
    expected.update(
        job=saved.job,
        plan=plan.sha256,
        journal=run.journal,
        reserved_cost=receipt["reserved_cost"],
        traffic=receipt["traffic"],
    )
    exact(receipt, expected)
    for seconds in (saved.manager_seconds, saved.server_seconds):
        if seconds is not None:
            require(type(seconds) in (int, float) and seconds >= 0 and math.isfinite(seconds))
    return identity, receipt


def _model(identity, run):
    exact(identity["compute"], {"device": run.device})
    exact(identity["engines"], run.engines)
    # Package versions are bound per run, weights and adapters across runs.
    return {k: v for k, v in identity.items() if k not in ("compute", "engines")}


def _metadata(row, run):
    (frame,) = row["raw"]["frames"]
    model = row["raw"]["model"]
    name = run.spec.profiles[0]["tagger"]["model"]
    require(WD_ALIASES.get(name, name) == WD_ALIASES.get(model["model_id"], model["model_id"]))
    geometry = frame["geometry"]
    result = row["result"]
    exact(result["schema_version"], 1)
    require(geometry["sam_model"] is None and result["settings"]["sam_model"] is None)
    require(set(result["settings"]) == {"sources", "options", "sam_model"})
    require("postprocessing" not in result and "postprocessing" not in frame)
    sources = []
    for source in geometry["yolo"]:
        item = dict(source)
        item.pop("model_path")
        item["model_identity"] = _model(item["model_identity"], run)
        sources.append(item)
    # Computation keys include device identity; compare crop parents by
    # detector name and region instead. Publications are unique to each job.
    names = {s["computation_key"]: s["source"] for s in row["stages"] if s["stage"] == "yolo_geometry"}
    crops = [
        [s["inputs"], [[names[p["geometry"]], p["region"]] for p in s["parents"]]]
        for s in row["stages"]
        if s["stage"] == "wd_crop"
    ]
    return {
        "identity": dict(row["identity"], ref=None),
        "rgb": row["rgb_sha256"],
        "pixels": frame["pixel_identity"],
        "model": _model(model["identity"], run),
        "geometry": dict(geometry, yolo=sources),
        "regions": frame["detectors"],
        "settings": [{k: v for k, v in s.items() if k != "model_path"} for s in frame["source_settings"]],
        "crops": crops,
        "caption": row["caption"],
    }


def _score(a, b, atol):
    probability(a)
    probability(b)
    delta = abs(a - b)
    require(delta <= atol)
    return delta


def _decision(a, b, atol, *, modeled):
    # Only model probabilities and their copies may drift, never assigned
    # scores, thresholds, status, reason, rule matches or source attribution.
    a, b = dict(a), dict(b)
    if modeled and "assigned_score" not in a and a.get("source") != "manual_rule":
        _score(a.pop("score"), b.pop("score"), atol)
    if modeled and a.get("model_score") is not None:
        _score(a.pop("model_score"), b.pop("model_score"), atol)
    exact(a, b)


def _tags(a, b, atol):
    for category in ("general", "character", "ratings"):
        require(a[category].keys() == b[category].keys())
        for tag, score in a[category].items():
            if category != "ratings" and a["provenance"].get(tag, {}).get("source") == "manual_rule":
                exact(score, b[category][tag])
            else:
                _score(score, b[category][tag], atol)
    require(a["provenance"].keys() == b["provenance"].keys())
    for tag, origin in a["provenance"].items():
        other = b["provenance"][tag]
        if origin.get("model_score") is not None:
            _score(origin["model_score"], other["model_score"], atol)
            origin, other = dict(origin, model_score=None), dict(other, model_score=None)
        exact(origin, other)
    for key in ("caption", "taglist"):
        exact(a[key], b[key])


def _copies(raw, filtered, additions):
    """Tie repeated probabilities to this side before allowing cross-device drift."""
    exact(raw["ratings"], filtered["ratings"])
    for tag in additions:
        category = "character" if tag in raw["character"] else "general"
        require(tag in filtered["decisions"][category])
    for category in ("general", "character"):
        scores = raw[category]
        decisions = filtered["decisions"][category]
        require(
            filtered[category].keys()
            == {tag for tag, item in decisions.items() if item["status"] == "accepted"}
        )
        for tag, item in decisions.items():
            if "assigned_score" in item:
                exact(item["assigned_score"], additions[tag])
                exact(item["score"], item["assigned_score"])
                exact(item["model_score"], scores.get(tag))
                if item["status"] == "accepted":
                    exact(
                        filtered["provenance"][tag],
                        {"source": "manual_rule", "assigned_score": item["assigned_score"]},
                    )
            elif tag in scores:
                exact(item["score"], scores[tag])
                require("model_score" not in item)
            else:
                # Removed/blocked additions need not carry assigned_score.
                require(item["status"] == "rejected" and "model_score" not in item)
                exact(item["score"], additions[tag])
        for tag, score in filtered[category].items():
            exact(score, decisions[tag]["score"])
    assigned = {
        tag
        for group in filtered["decisions"].values()
        for tag, item in group.items()
        if "assigned_score" in item and item["status"] == "accepted"
    }
    require(filtered["provenance"].keys() == assigned)


def _record(reader, row, name, i):
    def at(frame):
        return frame["full_image"] if i is None else frame["detectors"][name][i]

    (frame,) = row["raw"]["frames"]
    raw, filtered = reader.record(name, i, at(frame), at(row["result"]))
    additions = {}
    if i is not None:
        additions = next(
            source["add_tags_to_region"] for source in frame["source_settings"] if source["name"] == name
        )
    _copies(raw, filtered, additions)
    if i is None:
        merged = row["result"]["merged_tags"]
        exact(raw["ratings"], merged["ratings"])
        require(merged["provenance"].keys() == merged["general"].keys() | merged["character"].keys())
    return raw, filtered


def _expected_manual(settings, characters, winners):
    """Derive prefix/suffix obligations without trusting merged or its provenance."""
    options = settings["options"]
    if not options.get("prefix_tags") and not options.get("suffix_tags"):
        return {}
    # With no supplied output, the stock helper exposes every eligible tag
    # and resolves removal, ownership and regex matches. Ownership is per tag:
    # the helper itself adds all eligible prefix/suffix names to candidates.
    rules = manual_expectations(
        options, settings["sources"], characters, {"general": {}, "character": {}}, ()
    )
    expected = {}
    for item in rules:
        key = item["category"], item["tag"]
        if key in winners:
            # An accepted Full/crop result already supplied this tag.
            continue
        require(key not in expected)
        if item["reason"] == "manual_rule":
            item["status"] = "accepted"
        expected[key] = item
    return expected


def _merged_decisions(reader, result, characters):
    """Reconstruct winners from Manager-validated local→global decisions.

    Full precedes sorted detector names and region ids on equal scores.
    Manual prefix/suffix entries only fill absent tags. Store at most one
    winner per emitted tag, never all decisions or per-region score maps.
    """
    merged = result["merged_tags"]
    winners = {}
    pending = None
    for item in reader.decisions():
        category, tag, source = item["category"], item["tag"], item["source"]
        key = category, tag
        if source == "manual_rule":
            if pending is None:
                pending = _expected_manual(result["settings"], characters, winners)
            require(key in pending)
            manual_item(item, pending.pop(key))
        else:
            require(pending is None)
        if item["status"] == "accepted":
            score = item["score"]
            require(tag in merged[category])
            if source == "manual_rule":
                exact(score, 1.0)
                require(item["reason"] == "manual_rule" and key not in winners)
                rank = (2, "", 0)
                origin = {"source": source, "assigned_score": score}
            else:
                require(item["reason"] == ("merged" if score == merged[category][tag] else "lower_score"))
                region = item["region_id"]
                rank = (0, "", 0) if region is None else (1, source, region)
                address = "full" if region is None else f"{source}:{region}"
                if "assigned_score" in item:
                    exact(score, item["assigned_score"])
                    origin = {"source": "manual_rule", "region_source": address, "assigned_score": score}
                else:
                    origin = {"source": address, "model_score": score}
            priority = -score, rank
            if key not in winners or priority < winners[key][0]:
                winners[key] = priority, origin
        yield item
    # A missing entire tail must not bypass the check, even for rejected
    # rules or when a producer also omitted the merged tag and provenance.
    if pending is None:
        pending = _expected_manual(result["settings"], characters, winners)
    require(not pending)
    for category in ("general", "character"):
        for tag, score in merged[category].items():
            _, origin = winners[category, tag]
            exact(origin, merged["provenance"][tag])
            exact(score, origin.get("assigned_score", origin.get("model_score")))


def _decision_groups(reader, result, characters):
    """V2 fixes view order, but local additions can follow process-specific set order."""
    seen = set()
    stream = _merged_decisions(reader, result, characters)
    for view, items in groupby(stream, key=lambda item: (item["source"], item["region_id"])):
        require(view not in seen)
        seen.add(view)
        changes = {}
        for item in items:
            key = item["category"], item["tag"]
            require(key not in changes)
            # _receipts bound every other field to the local decision, which
            # _frame compared by tag. Only status/reason may change at merge.
            # Prefix/suffix items have no local copy; bind their complete body.
            changes[key] = (
                digest(item) if view[0] == "manual_rule" else (item["status"], item["reason"])
            )
        yield view, changes


def _frame(readers, runs, index, atol, labels):
    left, right = readers
    a, b = left.frame(index, 0), right.frame(index, 0)
    exact(_metadata(a, runs[0]), _metadata(b, runs[1]))
    _tags(a["result"]["merged_tags"], b["result"]["merged_tags"], atol)
    count = 0
    maximum = 0.0
    for (name, i), other in zip(locations(a), locations(b), strict=True):
        require((name, i) == other)
        raw, result = _record(left, a, name, i)
        peer, filtered = _record(right, b, name, i)
        for category in ("general", "character", "ratings"):
            require(raw[category].keys() == peer[category].keys())
            for tag, value in raw[category].items():
                maximum = max(maximum, _score(value, peer[category][tag], atol))
                count += 1
        _tags(result, filtered, atol)
        for category in ("general", "character"):
            decisions = result["decisions"][category]
            others = filtered["decisions"][category]
            require(decisions.keys() == others.keys())
            for tag, decision in decisions.items():
                _decision(decision, others[tag], atol, modeled=tag in raw[category])
        del raw, result, peer, filtered, decisions, others
    for first, second in zip(
        _decision_groups(left, a["result"], labels["character"]),
        _decision_groups(right, b["result"], labels["character"]),
        strict=True,
    ):
        require(first == second)
    return count, maximum


def compare(pins, local, remote, *, local_import, remote_import, vocabulary):
    """Return a bounded summary only after both validated streams end."""
    require(
        freeze(local, remote, atol=pins.atol, engine_differences=pins.engine_differences) == pins
        and local_import.job != remote_import.job
    )
    monitor = LowRamMonitor()

    def memory(size):
        require(monitor.preflight()["available_bytes"] >= RESERVE + size)

    memory(MIB)
    labels = dictionary(Path(vocabulary), local.spec.plan.vocabulary_sha256)
    runs = local, remote
    imports = local_import, remote_import
    validated = [_validate(run, saved, labels, memory) for run, saved in zip(runs, imports, strict=True)]
    frames = len(local.spec.entries)
    report = {"pins": asdict(pins), "frames": frames, "probabilities": 0, "max_abs_error": 0.0}
    with (
        _pinned(local_import.directory / "archive.jsonl", validated[0][0]) as left,
        _pinned(remote_import.directory / "archive.jsonl", validated[1][0]) as right,
    ):
        readers = Reader(left, memory), Reader(right, memory)
        for reader in readers:
            reader.section("header")
        for index in range(frames):
            try:
                count, maximum = _frame(readers, runs, index, pins.atol, labels)
            except Exception as exc:
                raise ValueError(f"tag V2 mismatch at frame {index}") from exc
            report["probabilities"] += count
            report["max_abs_error"] = max(report["max_abs_error"], maximum)
        for side, reader, run, saved, (_, receipt) in zip(
            ("local", "remote"), readers, runs, imports, validated, strict=True
        ):
            (counters,) = reader.section("end")["counters"]
            require(not reader.stream.read(1) and reader.file_hash.hexdigest() == receipt["link"]["sha256"])
            report[side] = {
                "plan": receipt["plan"],
                "job": saved.job,
                "receipt": saved.receipt_sha256,
                "device": run.device,
                "engines": dict(run.engines),
                "versions": run.spec.plan.versions_sha256,
                "manager": {"seconds": saved.manager_seconds, "traffic_bytes": receipt["traffic"]},
                "server": {"seconds": saved.server_seconds, "counters": counters},
            }
    return report
