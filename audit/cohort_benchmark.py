"""Private offline benchmark adapter. No scheduling, inference or billing.

Use Manager's search_snapshot and independently approved replay pins, final
selection and sealed control-group count. Commit digest(build_plan(...)) before
measurement. For project(), reload that pin and the authenticated journal pin
from operator storage, never from the measurement producer. The journal binds
each observation to digest(cell) in plan order. Include the journal commitment
in the visual handoff's source provenance; the returned measurements_sha256
is only the projection pin for SourcePins, not proof of provenance.
"""
from dataclasses import asdict, dataclass
from decimal import Decimal
import json

from manager.optimizer_contract import canonical, digest, validate_snapshot

from . import cohort_visual_report as report, danbooru_cohort_scorer as scorer


@dataclass(frozen=True, slots=True)
class BenchmarkPins:
    search_sha256: str
    manifest_sha256: str
    run_sha256: str
    control_groups: int
    a_sha256: str
    final: str
    final_sha256: str


def _require(ok):
    if not ok:
        raise ValueError("Invalid search benchmark evidence")


def build_plan(*, pins, snapshot, manifest, labels, vocabulary, run):
    """Return a deterministic private plan. Empty frame lists mean short only."""
    try:
        search = validate_snapshot(snapshot)
        _require(type(pins) is BenchmarkPins and type(pins.control_groups) is int
                 and pins.control_groups == manifest["control_groups"]
                 and digest(search) == pins.search_sha256 == manifest["search_sha256"]
                 and search["vocabulary_sha256"] == manifest["vocabulary_sha256"]
                 and manifest["profiles"]["A"] == pins.a_sha256
                 and manifest["profiles"][pins.final] == pins.final_sha256)
        summary = scorer.score(manifest, labels, vocabulary, run,
                               manifest_sha256=pins.manifest_sha256, run_sha256=pins.run_sha256)
        keys, pixels = [], set()
        for frame in search["frames"]:
            key = frame["id"]
            row = manifest["frames"][key]
            _require(frame["pixel_sha256"] not in pixels
                     and frame["image_sha256"] == row["image_sha256"]
                     and frame["label_sha256"] == row["label_sha256"]
                     and frame["label_status"] in ("verified", "unverified"))
            pixels.add(frame["pixel_sha256"])
            keys.append(key)
        _require(len(keys) == summary["frames"])
        profiles = ("A",) if pins.final == "A" else ("A", pins.final)
        cells = [dict(profile=p, profile_sha256=manifest["profiles"][p], mode=mode,
                      size=n, frames=keys[:n] if n <= len(keys) else [])
                 for n in report.SIZES for mode in report.MODES for p in profiles]
        return dict(part="search", pins=asdict(pins), frames=len(keys),
                    preliminary=summary["preliminary"], cells=cells)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("Invalid search benchmark inputs") from None


def _time(value):
    _require(type(value) is int and value >= 0)
    return value


def _result(cell, observation):
    """Monotonic nanoseconds, one caption-ready event per covered frame.

    Stage durations are exclusive wall seconds, not summed worker CPU time.
    Calls include loads and inference, including additional model counters.
    """
    _require(observation["cell_sha256"] == digest(cell))
    frames = cell["frames"]
    if "gap" in observation:
        code = observation["gap"]
        _require(set(observation) == {"cell_sha256", "gap"}
                 and code in report.GAPS and code != "missing"
                 and (code == "short") == (not frames))
        return dict(gap=code)

    _require(frames and set(observation) == {
        "cell_sha256", "frames", "start_ns", "end_ns", "captions", "metrics", "gaps"
    } and observation["frames"] == frames)
    start, end = _time(observation["start_ns"]), _time(observation["end_ns"])
    events = observation["captions"]
    _require(end > start and type(events) is dict and events.keys() == set(frames))
    ready = [_time(events[key]) for key in frames]
    _require(start <= min(ready) and max(ready) <= end)
    wall = (end - start) / 1e9
    metrics, gaps = observation["metrics"], observation["gaps"]
    _require(type(metrics) is dict and type(gaps) is dict
             and metrics.keys().isdisjoint(gaps)
             and metrics.keys() | gaps.keys() == report.EXTRA.keys()
             and all(code in report.GAPS and code not in ("missing", "short")
                     for code in gaps.values()))
    if "calls" in metrics:
        counters = metrics["calls"]
        _require(type(counters) is dict and scorer.CALLS <= counters.keys()
                 and all(type(n) is int and n >= 0 for n in counters.values()))
        metrics = dict(metrics, calls=sum(counters.values()))
    if cell["mode"] == "reuse_only":
        _require(metrics.get("calls") == 0)
    if "traffic_bytes" in metrics:
        _require(type(metrics["traffic_bytes"]) is int)
    for value in metrics.values():
        report._number(value)
    stages = (Decimal(str(value)) for k, value in metrics.items() if k.endswith("_s"))
    _require(sum(stages) <= Decimal(end - start) / 10**9)
    return dict(frames=frames, first_s=(min(ready) - start) / 1e9, wall_s=wall,
                gaps=gaps, **metrics)


def project(*, plan, plan_sha256, journal, journal_sha256, **inputs):
    """Rebuild the approved plan and project a complete operator journal.

    inputs are the same independent arguments as for build_plan. Pass the
    resulting measurements to prepare_package and its pin to SourcePins.
    """
    try:
        expected = build_plan(**inputs)
        _require(digest(expected) == plan_sha256 == digest(plan))
        log = json.loads(canonical(journal))
        _require(digest(log) == journal_sha256 and set(log) == {"plan_sha256", "observations"}
                 and log["plan_sha256"] == plan_sha256 and type(log["observations"]) is list)
        rows = [dict(profile=cell["profile"], mode=cell["mode"], size=cell["size"],
                     result=_result(cell, observation))
                for cell, observation in zip(expected["cells"], log["observations"], strict=True)]
        keys = [frame["id"] for frame in inputs["snapshot"]["frames"]]
        report._benchmarks(rows, keys, expected["pins"]["final"])
        return dict(measurements=rows, measurements_sha256=digest(rows))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        raise ValueError("Invalid search benchmark journal") from None
