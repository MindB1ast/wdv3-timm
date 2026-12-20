"""Private executor benchmark of a proper prefix of a full search archive.

Run once per approved reuse_only cell. Supply ReplayPins from independent
operator records, including the ENTIRE ordered search mapping. For an exact
archive use cohort_replay_benchmark.measure. Authenticate the benchmark
witness alongside the observation in operator storage; only the observation
goes to cohort_benchmark.project. No scoring stream or replay receipt.
"""
from contextlib import closing
from itertools import islice
from pathlib import Path
from time import perf_counter_ns as monotonic_ns

from .cohort_replay_benchmark import ReplayPins


def measure(*, cell, pins, archive, spec, receipt, vocabulary, target, admit,
            prepared=None):
    """Include full acceptance in both wall and first-caption latency."""
    from manager.optimizer_contract import digest, validate_profile
    from manager.pod_archive_check import dictionary
    from wdv3_server.archive_stream import PodRecords, V2
    from wdv3_server.inference import Inference
    from wdv3_server.replay import replay
    from wdv3_server.replay_projection import ProjectedStream

    from .cohort_benchmark import _require, _result, report, scorer

    _require(type(pins) is ReplayPins and type(spec) is Inference
             and spec.plan.role == "search" and spec.plan.sha256 == pins.plan_sha256
             and digest(receipt) == pins.archive_receipt_sha256 and receipt["schema"] == V2
             and digest(cell) == pins.cell_sha256
             and set(cell) == {"profile", "profile_sha256", "mode", "size", "frames"}
             and cell["mode"] == "reuse_only" and cell["profile"] in scorer.PROFILES
             and type(cell["size"]) is int and cell["size"] in report.SIZES
             and cell["size"] < len(spec.entries) == len(pins.frames))
    count = cell["size"]
    refs = tuple(ref for ref, _, _ in pins.frames)
    keys = [key for _, key, _ in pins.frames]
    frames = keys[:count]
    _require(all(type(key) is str and key for key in keys)
             and len(set(keys)) == len(keys) and frames == cell["frames"]
             and all((entry.ref, entry.image_sha256) == (ref, image)
                     for entry, (ref, _, image) in zip(spec.entries, pins.frames, strict=True)))
    facts = pins.expected_replay_facts
    profile = validate_profile(target)
    _require(len(facts["targets"]) == 1
             and facts["targets"][0]["profile_name"] == profile["name"]
             and facts["targets"][0]["profile_sha256"] == digest(profile)
             == cell["profile_sha256"])

    # Domain-separate the strict sequence from any production plan, even
    # internally. The archive itself always sees its original full plan.
    scope = dict(schema="cohort-benchmark-prefix-v1", cell_sha256=pins.cell_sha256,
                 source_plan_sha256=pins.plan_sha256,
                 archive_receipt_sha256=pins.archive_receipt_sha256,
                 full_mapping_sha256=digest(pins.frames), full_frames=len(keys),
                 target_facts_sha256=digest(facts), prefix_frames=count,
                 prefix_refs_sha256=digest(refs[:count]))
    scope_pin = digest(scope)
    captions = {}
    start = monotonic_ns()
    labels = dictionary(Path(vocabulary), spec.plan.vocabulary_sha256)
    source = PodRecords(Path(archive), spec, receipt["sha256"], receipt["size"], admit)
    verify_start = monotonic_ns()
    # Stock acceptance reproduces ALL archived profiles, checks EOF and
    # receipt and scans the complete spool for missing crops before return.
    with closing(replay(source, spec.plan, spec.entries, spec.profiles, labels,
                        targets=(profile,), receipt=receipt, memory=admit,
                        prepared=prepared)) as rows:
        accepted = monotonic_ns()
        _require(start <= verify_start <= accepted)
        # Bound the lazy target work, not the source. Exhausting islice
        # never requests target N+1. Its EOF is only a benchmark boundary.
        stream = ProjectedStream(islice(rows, count), plan_sha256=scope_pin,
                                 expected_replay_facts=facts, expected_refs=refs[:count])
        previous = accepted
        for row in stream:
            ready = monotonic_ns()
            _require(ready >= previous)
            captions[frames[row["index"]]] = ready
            previous = ready
        terminal = stream.terminal
        _require(terminal["end"] == scope_pin and terminal["rows"] == count
                 and terminal["by_target"] == {"0": count})
    end = monotonic_ns()
    # Strict projection checked zero model calls on each selected row.
    observation = dict(cell_sha256=pins.cell_sha256, frames=frames,
                       start_ns=start, end_ns=end, captions=captions,
                       metrics={"calls": dict.fromkeys(scorer.CALLS, 0)},
                       gaps=dict.fromkeys(report.EXTRA.keys() - {"calls"}, "not_recorded"))
    _result(cell, observation)
    witness = dict(scope, verification_ns=accepted - verify_start,
                   prefix_sequence_sha256=terminal["sequence_sha256"],
                   observation_sha256=digest(observation))
    return dict(observation=observation, benchmark_witness=witness)
