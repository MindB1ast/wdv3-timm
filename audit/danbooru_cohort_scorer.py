"""Pure, operator-side scoring of pinned search projections. No Manager or data loaders."""
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
import re

from .dot_research_selection import label_sha256


MIN_GROUPS = 5
PROFILES = {"A", "C", "E", "G-fast", "G", "H"} | {f"P{i:02}" for i in range(1, 25)}
CALLS = {"wd_load", "wd_inference", "yolo_load", "yolo_inference", "sam_inference"}
SIZES = ("small", "medium", "large")


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def _require(ok):
    if not ok:
        raise ValueError("Invalid or incomplete search projection")


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _tags(values):
    _require(type(values) is list and all(type(t) is str and t and t.isprintable()
                                         and not any(c.isspace() for c in t) for t in values))
    return set(values)


def _vocabulary(raw, pin):
    _require(type(raw) is bytes and sha256(raw).hexdigest() == pin)
    rows = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    _require(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames)
             and {"name", "category"} <= set(rows.fieldnames))
    seen, general = set(), set()
    for row in rows:
        _require(None not in row and None not in row.values() and row["category"] in {"0", "4", "9"})
        name, = _tags([row["name"]])
        _require(name not in seen)
        seen.add(name)
        if row["category"] == "0":
            general.add(name)
    _require(general)
    return general


def _complete(row):
    calls = row["model_calls"]
    _require(row.get("part", "search") == "search"
             and row["complete"] is True and row["mode"] == "reuse_only"
             and type(calls) is dict and CALLS <= calls.keys()
             and all(type(n) is int and n == 0 for n in calls.values()))


def _divide(a, b):
    return Fraction(a, b) if b else Fraction(0)


def _rates(share, recall):
    return dict(match_share=share, recall=recall, f1=_divide(2*share*recall, share+recall))


def _metrics(rows):
    # Tuple = matched, emitted, reference. Macro averages are over frames, not tags.
    matches, emitted, reference = map(sum, zip(*rows))
    micro = _rates(_divide(matches, emitted), _divide(matches, reference))
    macro = _rates(sum(_divide(m, e) for m, e, _ in rows) / len(rows),
                   sum(_divide(m, r) for m, _, r in rows) / len(rows))
    return dict(matches=matches, emitted=emitted, reference=reference, missing=reference-matches,
                unconfirmed=emitted-matches, micro=micro, macro=macro)


def _aggregate(rows):
    full = _metrics([(m, e, r) for m, e, r, _ in rows])
    reachable = _metrics([(m, e, r-oov) for m, e, r, oov in rows])
    return dict(frames=len(rows), all=full, reachable=reachable, oov=sum(row[3] for row in rows))


def _public_numbers(data):
    if isinstance(data, dict):
        return {key: _public_numbers(value) for key, value in data.items()}
    return float(data) if isinstance(data, Fraction) else data


def _score(manifest, labels, vocabulary, run, manifest_sha256, run_sha256):
    _require(digest(manifest) == manifest_sha256 == run["manifest_sha256"]
             and digest(run) == run_sha256 and manifest["part"] == run["part"] == "search"
             and manifest["schema"] == "cohort-score-v1")
    general = _vocabulary(vocabulary, manifest["vocabulary_sha256"])
    frames, profiles = manifest["frames"], manifest["profiles"]
    _require(type(frames) is dict and frames and type(labels) is dict and frames.keys() == labels.keys()
             and type(profiles) is dict and "A" in profiles and profiles.keys() <= PROFILES
             and all(_pin(pin) for pin in profiles.values()) and len(set(profiles.values())) == len(profiles)
             and type(run["results"]) is dict and profiles.keys() == run["results"].keys())
    _complete(run)
    references, images, groups = {}, set(), set()
    for key, frame in frames.items():
        image, group, size = frame["image_sha256"], frame["group"], frame["size"]
        _require(frame.get("part", "search") == labels[key].get("part", "search") == "search"
                 and type(key) is str and key and _pin(image) and image not in images
                 and type(group) is str and group and size in SIZES)
        images.add(image)
        groups.add(group)
        reference = _tags(labels[key]["general"])
        _require(label_sha256(reference) == frame["label_sha256"])
        references[key] = (reference, len(reference - general))

    totals, costs = {}, {}
    for name, result in run["results"].items():
        _complete(result)
        cost = result["cost_us"]
        _require(type(cost) is int and cost >= 0 and result["profile_sha256"] == profiles[name]
                 and type(result["frames"]) is dict and result["frames"].keys() == frames.keys())
        costs[name] = cost
        rows = {}
        for key, cell in result["frames"].items():
            _require(set(cell) == {"complete", "image_sha256", "merged_tags"}
                     and cell["complete"] is True and cell["image_sha256"] == frames[key]["image_sha256"])
            predicted = _tags(cell["merged_tags"]["general"])
            _require(predicted <= general)
            reference, oov = references[key]
            rows[key] = (len(predicted & reference), len(predicted), len(reference), oov)
        totals[name] = _aggregate(list(rows.values()))

    def macro(name):
        return totals[name]["all"]["macro"]

    eligible = [name for name in sorted(profiles) if macro(name)["recall"] >= macro("A")["recall"]]
    best = max(eligible, key=lambda name: (macro(name)["f1"], -costs[name], name == "A"))
    return dict(status="research_only", eligible=False, profiles=_public_numbers(totals),
                cost_us=costs, selected=best, frames=len(frames), groups=len(groups))


def score(manifest, labels, vocabulary, run, *, manifest_sha256, run_sha256):
    """Private result only. Unknown control-group count is always preliminary."""
    try:
        result = _score(manifest, labels, vocabulary, run, manifest_sha256, run_sha256)
        count = manifest.get("control_groups", 0)
        _require(type(count) is int and count >= 0)
        return dict(result, preliminary=result["frames"] < 100 or result["groups"] < MIN_GROUPS
                    or count < 20)
    except (KeyError, TypeError, ValueError, AttributeError, csv.Error, OverflowError, RecursionError):
        raise ValueError("Invalid or incomplete search projection") from None


def population(manifest):
    """Fixed search scope, independent of which round's profiles are being scored."""
    return digest({k: v for k, v in manifest.items() if k != "profiles"})


def initial_history(scope):
    """Operator-only genesis, once per sealed population, never on a missing file."""
    _require(_pin(scope))
    return dict(schema="cohort-disclosures-v1", population=scope, rounds=[])


def project(manifest, labels, vocabulary, run, *, manifest_sha256, run_sha256,
            history=None, history_sha256=None):
    """Return (agent view, next PRIVATE ledger). Commit the latter before disclosure."""
    report = score(manifest, labels, vocabulary, run, manifest_sha256=manifest_sha256,
                   run_sha256=run_sha256)
    denied = {"suppressed": True}, None
    if history is None or history_sha256 is None or report["groups"] < MIN_GROUPS:
        return denied
    try:
        base = initial_history(population(manifest))
        rounds = history["rounds"]
        _require(digest(history) == history_sha256 and type(rounds) is list
                 and history == dict(base, rounds=rounds))
        frames = manifest["frames"]
        groups = [frames[key]["group"] for key in sorted(frames)]
        previous = {}

        def supported(values):
            columns = [row["values"] for row in previous.values()]
            if any(len({g for g, a, b in zip(groups, old, values, strict=True)
                        if a != b}) < MIN_GROUPS for old in columns):
                return False
            # A contrast of three (or more) releases can isolate a rare intersection
            # even when every pair differs widely. Count groups, never frame rows.
            support = {}
            for group, pattern in zip(groups, zip(*columns, values, strict=True), strict=True):
                support.setdefault(pattern, set()).add(group)
            return all(len(distinct) >= MIN_GROUPS for distinct in support.values())

        for index, batch in enumerate(rounds):
            _require(set(batch) == {"index", "released"} and type(batch["index"]) is int
                     and batch["index"] == index and type(batch["released"]) is dict and batch["released"])
            for name, row in batch["released"].items():
                values = row["values"]
                _require(set(row) == {"values", "profile"} and name in PROFILES
                         and name not in previous and _pin(row["profile"])
                         and type(values) is list and len(values) == len(groups)
                         and all(_pin(v) for v in values) and supported(values))
                previous[name] = row
        public, released = {}, {}
        for name in sorted(run["results"]):
            result = run["results"][name]
            values = [digest(sorted(set(result["frames"][k]["merged_tags"]["general"])))
                      for k in sorted(frames)]
            row = dict(profile=result["profile_sha256"], values=values)
            if name in previous:
                _require(previous[name] == row)
                continue
            if not supported(values):
                continue
            previous[name] = released[name] = row
            # Fixed full-population rates only, no ranks, slices, costs or counts.
            public[name] = {
                scope: {metric: round(value, 2) for metric, value in
                        report["profiles"][name][scope]["macro"].items()}
                for scope in ("all", "reachable")}
        if not public:
            return denied
        base["rounds"] = [*rounds, dict(index=len(rounds), released=released)]
        return dict(suppressed=False, profiles=public), base
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        return denied
