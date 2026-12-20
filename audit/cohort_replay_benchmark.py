"""Private executor-side measurement of one complete V2 search replay.

Load pins from the operator's approved cell, sealed search mapping, archive
acceptance and approved target facts, independently of the files being timed.
Keep the receipt alongside the authenticated journal; only the observation
goes into cohort_benchmark.project. This does not authorize subset plans.
"""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns as monotonic_ns


@dataclass(frozen=True, slots=True)
class ReplayPins:
    cell_sha256: str
    plan_sha256: str
    archive_receipt_sha256: str
    # In approved order, from the split, not zipped from the replay output.
    frames: tuple[tuple[str, str, str], ...]  # ref, frame_id, image_sha256
    expected_replay_facts: dict


def measure(*, cell, pins, archive, spec, receipt, vocabulary, target, admit,
            prepared=None):
    """Run on the isolated replay executor. Propagate refusal, never a prefix."""
    from manager.optimizer_contract import digest, validate_profile
    from manager.pod_archive_check import dictionary
    from wdv3_server.archive_stream import PodRecords
    from wdv3_server.inference import Inference
    from wdv3_server.replay import replay
    from wdv3_server.replay_projection import ProjectedStream

    from .cohort_benchmark import _require, _result, report, scorer

    _require(type(pins) is ReplayPins and type(spec) is Inference
             and spec.plan.role == "search" and spec.plan.sha256 == pins.plan_sha256
             and digest(receipt) == pins.archive_receipt_sha256
             and digest(cell) == pins.cell_sha256
             and set(cell) == {"profile", "profile_sha256", "mode", "size", "frames"}
             and cell["mode"] == "reuse_only" and cell["profile"] in scorer.PROFILES
             and type(cell["size"]) is int and cell["size"] in report.SIZES
             and cell["size"] == len(spec.entries) == len(pins.frames))
    refs = tuple(ref for ref, _, _ in pins.frames)
    frames = [key for _, key, _ in pins.frames]
    _require(all(type(key) is str and key for key in frames)
             and len(set(frames)) == len(frames) and frames == cell["frames"]
             and all((entry.ref, entry.image_sha256) == (ref, image)
                     for entry, (ref, _, image) in zip(spec.entries, pins.frames, strict=True)))
    facts = pins.expected_replay_facts
    profile = validate_profile(target)
    # The benchmark code (e.g. A) need not be the profile's internal name.
    _require(len(facts["targets"]) == 1
             and facts["targets"][0]["profile_name"] == profile["name"]
             and facts["targets"][0]["profile_sha256"] == digest(profile)
             == cell["profile_sha256"])

    start = monotonic_ns()
    labels = dictionary(Path(vocabulary), spec.plan.vocabulary_sha256)
    source = PodRecords(Path(archive), spec, receipt["sha256"], receipt["size"], admit)
    captions = {}
    previous = start
    # replay() itself verifies and spools the entire archive before returning.
    with closing(replay(source, spec.plan, spec.entries, spec.profiles, labels,
                        targets=(profile,), receipt=receipt, memory=admit,
                        prepared=prepared)) as rows:
        stream = ProjectedStream(rows, plan_sha256=pins.plan_sha256,
                                 expected_replay_facts=facts, expected_refs=refs)
        for row in stream:
            ready = monotonic_ns()
            _require(ready >= previous)
            captions[frames[row["index"]]] = ready
            previous = ready
        verified = stream.replay_receipt
    end = monotonic_ns()
    _require(verified["by_target"] == {"0": len(frames)}
             and verified["model_calls"] == 0)
    observation = dict(cell_sha256=pins.cell_sha256, frames=frames,
                       start_ns=start, end_ns=end, captions=captions,
                       metrics={"calls": dict.fromkeys(scorer.CALLS, verified["model_calls"])},
                       gaps=dict.fromkeys(report.EXTRA.keys() - {"calls"}, "not_recorded"))
    _result(cell, observation)
    return dict(observation=observation, replay_receipt=verified)
