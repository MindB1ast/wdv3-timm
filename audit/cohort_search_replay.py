"""Private operator replay. Inputs are sealed search-only projections and local receipts."""
import argparse
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

from manager import optimizer_data
from manager.optimizer_contract import profile_digest, snapshot_digest, validate_profile
from manager.optimizer_planner import candidate_profile
from Scripts.artifact_store import ArtifactStore, check_id
from manager.locking import locked
from Scripts.optimizer_versions import observed_versions
from Scripts.remote_snapshot import bound_versions, checking_import, snapshot, campaign_versions
from . import cohort_registry
from . import danbooru_cohort_scorer as scorer
from . import remote_package as package


NAMES = ("A", "C", "E", "G-fast", "G", "H")
# One commitment to the six ordered operation lists; no private paths or rules.
DEFINITIONS = "8ba1e6964291a5e66a4bae25693746dfe5856c547087a1d8942fa7a56a9c9ac4"


def require(ok):
    if not ok:
        raise ValueError("invalid search replay")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def read(path, pin=None):
    with package.regular(path).open("rb") as stream:
        require(os.path.samestat(os.fstat(stream.fileno()), package.regular(path).stat()))
        raw = stream.read((32 << 20) + 1)
    require(0 < len(raw) <= 32 << 20)
    if pin is not None:
        require(sha256(raw).hexdigest() == check_id(pin))
    return json.loads(raw, object_pairs_hook=unique)


def search(base):
    catalog = package.regular(Path(base["catalog"]) / "catalog.sqlite3")
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        optimizer_data.assert_search_open(db, base["split"])
        data = optimizer_data.search_snapshot(db, base["split"])
        groups = dict(db.execute("SELECT frame_id,group_key FROM optimizer_split_frames "
                                 "WHERE split=? AND part='search'", (base["split"],)))
        split = package.split_pin(db, base["split"])
    require(snapshot_digest(data) == base["snapshot_sha256"])
    return dict(data, membership=groups, split_sha256=split)


def profiles(base, configs):
    candidates = read(configs / "candidates.json")
    changes = {name: candidates[name] for name in NAMES[:-1]}
    changes["H"] = read(configs / "H-local.json")
    require(sha256(package.canonical(changes)).hexdigest() == DEFINITIONS)
    baseline = validate_profile(base["baseline_profile"])
    # Same projection as delivery_profiles: the only removable detector is disabled SAM.
    pilot = package.delivery_profiles(baseline, base["bounds"])
    baseline["detectors"] = [d for d in baseline["detectors"] if d["name"] in package.YOLO]

    def normalized(profile):
        profile.update(name="pilot", description="", metadata={})
        for detector in profile["detectors"]:
            detector["model_path"] = package.YOLO[detector["name"]]
        return validate_profile(profile)

    result = {k: normalized(v) for k, v in pilot.items()}
    for name, ops in changes.items():
        filtered = []
        for op in ops:
            if op.get("detector") == "accessory_sam":
                require(op == dict(op="set_enabled", detector="accessory_sam", enabled=False))
            else:
                filtered.append(op)
        candidate = normalized(candidate_profile(baseline, filtered, base["bounds"]))
        if name in pilot:
            require(candidate == result[name])
        result[name] = candidate
    require(len({profile_digest(result[n]) for n in NAMES}) == len(NAMES))
    return result


def resources(directory):
    models = directory / "models"
    return dict(wd_models={package.WD: models / "wd"},
                yolo_models={name: models / name for name in package.YOLO.values()})


def version(directory):
    return campaign_versions(bound_versions(observed_versions(resources(directory)), "0"*64, package.ROOT))


def receipts(request, data):
    rows = request["portions"]
    require(type(rows) is list and rows)
    total = len(data["frames"])
    for field in ("ref", "approval", "plan_sha256"):
        require(len({check_id(r[field]) for r in rows}) == len(rows))
    offset = 0
    for index, row in enumerate(rows):
        directory = Path(row["directory"])
        plan = read(directory / "plan.json", row["plan_sha256"])
        require(package.operation(plan) == package.COHORT_OPERATION
                and package.campaign(plan) == request["campaign_sha256"])
        batch = plan["batch"]
        indices = package.batch_range(batch)
        require(batch["index"] == index and batch["total"] == total and indices.start == offset)
        offset = indices.stop
        yield row, directory, plan, data["frames"][indices.start:indices.stop]
    require(offset == total)


def restore(base, row, directory, plan):
    from .remote_import import ImportSession, MAX_LOG, bounded
    job = dict(base, batch=plan["batch"], limits=plan["limits"])
    require(package.verify_before_delivery(directory, row["plan_sha256"], job))
    store_path = Path(row["store"])
    package.regular(store_path / "index.sqlite3")
    log = bounded(store_path / "quarantine" / row["approval"] / "cuda.jsonl", MAX_LOG)
    permit = json.loads(log.splitlines()[0], object_pairs_hook=unique)["permit"]
    store = ArtifactStore(directory / "inputs", store_path)
    session = ImportSession(store, directory, permit, row["approval"])
    session.restore(row["ref"])
    producer = snapshot(store, row["ref"], verify=True)
    require(producer["search"] == base["snapshot_sha256"] and producer["repeat"]
            and producer["frames"] == [f["image_sha256"] for f in plan["frames"]])
    return store, producer, scorer.digest([permit["environment"], producer["producer"]]), session


def blocked(*args, **kwargs):
    raise RuntimeError("model execution prohibited")


def zero(row):
    calls = row["costs"]["model_calls"]
    require(row["complete"] is True and not row["issues"] and type(calls) is dict
            and scorer.CALLS <= calls.keys() and all(type(x) is int and x == 0 for x in calls.values()))
    return calls


def seconds(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0)
    return Decimal(str(value))


def micros(value):
    return int((value * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))


def general_tags(merged, categories):
    for group in ("general", "character"):
        values = merged[group]
        require(type(values) is dict and all(categories.get(t) == group for t in values)
                and all(type(v) in (int, float) and 0 <= v <= 1 for v in values.values()))
    return sorted(merged["general"])


def signature(cell, profile, pins):
    sources = {d["name"] for d in profile["detectors"] if d["enabled"]}
    geometry = cell["geometry"]
    names = [s["name"] for s in geometry["yolo"]]
    require(cell["complete"] is True and not cell["issues"] and not geometry["sam"]
            and not geometry.get("sam_model") and len(names) == len(sources)
            and set(names) == set(cell["regions"]) == sources)
    keys = []
    for action in cell["actions"]:
        key = action["computation_key"]
        require(action["status"] == "reused" and pins[key] == action["artifact_id"])
        keys.append(key)
    require(keys)
    return tuple(sorted(sources)), scorer.digest([sorted(keys), geometry, cell["model"]])


def collect(series, plan, producer, variants, frames, categories, results, times):
    from .remote_cuda import repeat_digest
    require(series["mode"] == "reuse_only" and series["results"].keys() == variants.keys())
    zero(series)
    controls = {k: series["results"][k] for k in "ABCDEF"}
    require(repeat_digest(dict(series, results=controls), plan, producer["stages"],
                          producer["approval"]) == producer["repeat"])
    mapping = {f["id"]: original for f, original in zip(plan["frames"], frames, strict=True)}
    by_source = {}
    for name, profile in variants.items():
        row = series["results"][name]
        calls = zero(row)
        require(row["plan"]["mode"] == "reuse_only" and row["plan"]["ready"] is True
                and row["plan"]["profile_digest"] == profile_digest(profile)
                and row["frames"].keys() == mapping.keys())
        if name in results:
            times[name] += seconds(row["costs"]["filter_seconds"])
            results[name]["model_calls"].update(calls)
        for opaque, cell in row["frames"].items():
            sources, evidence = signature(cell, profile, producer["stages"])
            require(by_source.setdefault((opaque, sources), evidence) == evidence)
            tags = general_tags(cell["merged_tags"], categories)
            if name in results:
                original = mapping[opaque]
                target = results[name]["frames"]
                require(original["id"] not in target)
                target[original["id"]] = dict(complete=True, image_sha256=original["image_sha256"],
                                              merged_tags=dict(general=tags))


def calculate(request, configs):
    from Scripts.optimizer_executor import CandidateExecutor
    from .remote_import import bounded, dictionary
    started = perf_counter()
    base = request["base"]
    require(request["schema"] == "search-replay-v1" and "batch" not in base)
    data = search(base)
    parts = list(receipts(request, data))
    first = parts[0][2]
    require(data["split_sha256"] == first["split_sha256"])
    common, entries = cohort_registry.complete(base, first, request["portions"], request["registry_sha256"])
    variants = profiles(base, configs)
    labels = read(request["labels"], check_id(request["labels_sha256"]))
    manifest = dict(schema="cohort-score-v1", part="search", frames={},
                    search_sha256=base["snapshot_sha256"], control_groups=request["control_groups"],
                    vocabulary_sha256=data["vocabulary_sha256"],
                    profiles={n: profile_digest(variants[n]) for n in NAMES})
    for f in data["frames"]:
        require(f["label_status"] == "unverified" and data["membership"][f["id"]])
        pixels = f["width"] * f["height"]
        size = "small" if pixels < 512**2 else "medium" if pixels < 1024**2 else "large"
        manifest["frames"][f["id"]] = dict(size=size, group=data["membership"][f["id"]],
                                            image_sha256=f["image_sha256"], label_sha256=f["label_sha256"])
    require(labels.keys() == manifest["frames"].keys())
    for label in labels.values():
        require(set(label) == {"general"})
    results = {n: dict(profile_sha256=pin, mode="reuse_only", complete=True, frames={}, model_calls={})
               for n, pin in manifest["profiles"].items()}
    times = dict.fromkeys(NAMES, Decimal(0))
    timings = []
    environment = None
    for (row, directory, plan, frames), entry in zip(parts, entries, strict=True):
        before = perf_counter()
        require(plan["profiles"] == {k: variants[k] for k in "ABCDEF"}
                and [f["image_sha256"] for f in plan["frames"]] == [f["image_sha256"] for f in frames])
        store, producer, current, session = restore(base, row, directory, plan)
        require(entry["versions"] == [current, request["local_sha256"]])
        if environment is None:
            environment = current
            csv = directory / "models/wd/selected_tags.csv"
            vocabulary = bounded(csv, 32 << 20)
            categories = {name: group for group, name in dictionary(csv)}
        require(current == environment and producer["vocabulary"] == data["vocabulary_sha256"])
        with checking_import(row["ref"]):
            executor = CandidateExecutor(store, remote_snapshot=row["ref"], **resources(directory),
                                         hooks=dict.fromkeys(("wd", "yolo", "sam"), blocked))
        require(campaign_versions(executor._local_pin) == request["local_sha256"])
        ready = perf_counter()
        series = executor.run_series(variants, plan["frames"], mode="reuse_only",
                                     low_ram={"group_runner": blocked})
        ran = perf_counter()
        collect(series, plan, producer, variants, frames, categories, results, times)
        timings.append(dict(verify_s=ready-before, replay_s=ran-ready,
                            assembly_s=series["costs"]["calculation_seconds"],
                            filter_s=series["costs"]["filter_seconds"], parity_s=perf_counter()-ran))
        del series, executor, session
    for name, row in results.items():
        row["cost_us"] = micros(times[name])
    run = dict(part="search", manifest_sha256=scorer.digest(manifest), mode="reuse_only",
               complete=True, model_calls=dict.fromkeys(scorer.CALLS, 0), results=results)
    require(search(base) == data and profiles(base, configs) == variants)
    pins = dict(manifest_sha256=run["manifest_sha256"], run_sha256=scorer.digest(run))
    scoring = perf_counter()
    report = scorer.score(manifest, labels, vocabulary, run, **pins)
    cohort_registry.complete(base, first, request["portions"], request["registry_sha256"])
    report["remote_snapshot"] = cohort_registry.publish(common, first, entries)
    report.update(**pins, population=scorer.population(manifest), portions=timings,
                  producer_sha256=environment, model_calls=run["model_calls"],
                  scoring_s=perf_counter()-scoring, wall_s=perf_counter()-started)
    return report, (manifest, labels, vocabulary, run), pins


def witnesses(directory):
    seal = read(directory / "seal")
    store = Path(seal["store"])
    require(cohort_registry.digest(read(store / "store.json")) == seal["marker"])
    return store / "disclosure-heads" / check_id(seal["campaign"])


def evidence(directory):
    return {f.name for f in directory.iterdir()
            if f.name.casefold().startswith(("used-", "disclosures", ".pending-"))}


def init_history(directory, population):
    history = scorer.initial_history(population)
    with locked(directory / "lock"):
        require(not evidence(directory))
        archive = witnesses(directory)
        # A second, exclusive witness outside the registry survives loss of its journal.
        archive.mkdir(parents=True, mode=0o700, exist_ok=False)
        save(archive / "0", scorer.digest(history))
        save(directory / "disclosures", history)
    return scorer.digest(history)


def checked_history(directory, expected):
    """Caller holds the campaign lock. Every past prefix must have both witnesses."""
    history = read(directory / "disclosures")
    require(scorer.digest(history) == check_id(expected))
    rounds = history["rounds"]
    require(type(rounds) is list and len(rounds) <= len(scorer.PROFILES))
    archive = witnesses(directory)
    require({p.name for p in archive.iterdir()} == {str(i) for i in range(len(rounds)+1)})
    files = {"disclosures"}
    for i in range(len(rounds)+1):
        prefix = dict(history, rounds=rounds[:i])
        pin = scorer.digest(prefix)
        require(read(archive / str(i)) == pin)
        if i < len(rounds):
            name = "used-" + pin
            require(scorer.digest(read(directory / name)) == pin)
            files.add(name)
    require(evidence(directory) == files)
    return history


def replay(request, configs):
    directory = cohort_registry.root(request["base"])
    history = None
    if "history_sha256" in request:
        with locked(directory / "lock"):
            history = checked_history(directory, request["history_sha256"])
    report, inputs, pins = calculate(request, configs)
    agent, ledger = {"suppressed": True}, None
    if history is not None:
        agent, ledger = scorer.project(*inputs, **pins,
                                       history=history, history_sha256=request["history_sha256"])
    return report, agent, ledger


def save(path, data):
    with path.open("xb") as stream:
        stream.write(package.canonical(data))
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("version").add_argument("directory", type=Path)
    run = commands.add_parser("run")
    for key in ("request", "configs", "output"):
        run.add_argument(key, type=Path)
    run.add_argument("--sha256", required=True)
    genesis = commands.add_parser("init-history")
    genesis.add_argument("request", type=Path)
    genesis.add_argument("--sha256", required=True)
    genesis.add_argument("--population", required=True)
    args = parser.parse_args(argv)
    if args.action == "version":
        print(version(args.directory))
        return
    request = read(args.request, check_id(args.sha256))
    directory = cohort_registry.root(request["base"])
    if args.action == "init-history":
        require("history_sha256" not in request)
        print(init_history(directory, args.population))
        return
    report, agent, ledger = replay(request, args.configs)
    args.output.mkdir(mode=0o700, exist_ok=False)
    if ledger is not None:
        # A given history head can be consumed only once in the private ledger directory.
        from Scripts.artifact_store import atomic_write
        with locked(directory / "lock"):
            path = directory / "disclosures"
            previous = checked_history(directory, request["history_sha256"])
            require(dict(ledger, rounds=ledger["rounds"][:-1]) == previous)
            save(directory / ("used-" + request["history_sha256"]), previous)
            save(witnesses(directory) / str(len(ledger["rounds"])), scorer.digest(ledger))
            atomic_write(path, package.canonical(ledger))
            report["next_history_sha256"] = scorer.digest(ledger)
            checked_history(directory, report["next_history_sha256"])
    save(args.output / "operator.json", dict(report, request_sha256=args.sha256))
    save(args.output / "agent.json", agent)


if __name__ == "__main__":
    def offline(event, _):
        if event.startswith("socket.") and event != "socket.gethostname":
            raise RuntimeError("offline only")

    sys.addaudithook(offline)
    try:
        main()
    except Exception:
        raise SystemExit("Local replay refused; no disclosure authorized") from None
