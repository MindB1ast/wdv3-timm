"""Full ten-frame V2 acceptance, five fresh target frames per measurement.

Trust boundary: instrumentation checks the executor here. A witness binds
data but cannot prove work or clock readings from an untrusted executor;
the operator must authenticate its origin and journal independently.
"""
from dataclasses import asdict, replace
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit import cohort_replay_prefix as prefix
from audit import test_cohort_replay_benchmark as benchmark
from audit.test_pod_clean_replay import _without_models
from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal


class ReplayPrefix(unittest.TestCase):
    def test_manager_refuses_partial_coverage(self):
        _check_scoring_gate(self)

    def test_isolated_prefix(self):
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            self.skipTest(error.reason)
        python = sys.executable
        if not all(find_spec(name) is not None for name in ("simple_parsing", "numpy", "PIL")):
            python = benchmark.fixture._phase_python("replay")
        with tempfile.TemporaryDirectory() as directory:
            with _without_models():
                _prepare_ten(Path(directory))
            for args in (("audit.test_pod_archive_to_history", "--phase", "producer"),
                         ("audit.test_cohort_replay_prefix", "--executor")):
                worker = subprocess.run(
                    [python, "-B", "-m", *args, directory], cwd=benchmark.fixture.REPO_ROOT,
                    capture_output=True, text=True, timeout=600)
                self.assertEqual(worker.returncode, 0, worker.stderr[-4000:])
            witness = json.loads((Path(directory) / "witness.json").read_text("utf-8"))
            _check_scoring_gate(self, witness)


def _prepare_ten(root):
    from manager.optimizer_contract import digest
    from wdv3_server.manifest import schedule

    benchmark._prepare(root)
    spec = benchmark.fixture._load_spec(root)
    path = root / "bindings.json"
    bindings = json.loads(path.read_text("utf-8"))
    bindings.extend([f"{i:032x}", f"{100-i}.png", digest(i)] for i in range(5, 10))
    entries = tuple(replace(spec.entries[0], ref=ref, image_sha256=image)
                    for ref, _, image in bindings)
    plan = replace(spec.plan, inputs=tuple(e.commitment for e in entries), ends=schedule(entries))
    path.write_text(json.dumps(bindings), encoding="utf-8")
    (root / "spec.json").write_text(
        json.dumps(asdict(replace(spec, plan=plan, entries=entries))), encoding="utf-8")


def _expected_sequence(pins, rows):
    """Rebuild the chain from stock results, without the projector or witness."""
    from manager.optimizer_contract import digest
    from Scripts.optimizer_parity import frame_signature

    scope = dict(schema="cohort-benchmark-prefix-v1", cell_sha256=pins.cell_sha256,
                 source_plan_sha256=pins.plan_sha256,
                 archive_receipt_sha256=pins.archive_receipt_sha256,
                 full_mapping_sha256=digest(pins.frames), full_frames=10,
                 target_facts_sha256=digest(pins.expected_replay_facts), prefix_frames=5,
                 prefix_refs_sha256=digest([ref for ref, _, _ in pins.frames[:5]]))
    seq = digest(["pod-replay-projection-v1", digest(scope)])
    target = pins.expected_replay_facts["targets"][0]
    for i, (row, (ref, _, _)) in enumerate(zip(rows, pins.frames[:5], strict=True)):
        result = row["result"]
        parity = digest(["pod-parity-v1", i, ref, frame_signature(result)])
        record = [i, ref, 0, target["profile_name"], target["profile_sha256"],
                  sorted(result["merged_tags"]["general"].items()), parity]
        seq = digest([seq, record])
    return seq


def _check_scoring_gate(test, witness=None):
    """Manager only. Synthetic strict replay under one fixed ten-entry plan."""
    from audit import test_pod_scoring as fx

    case = fx.PodScoring()
    case.setUp()
    frames = {f"frame-{i}": dict(fx.FRAMES["frame-2"], group=f"g{i % 2}",
                                image_sha256=fx.pin(f"img-{i}")) for i in range(10)}
    case.rows_split = fx.rows_for_frames(frames)
    entries = tuple(fx.Original(row["ref"], row["image_sha256"], 456, "png",
                                *fx._DIMS["large"]) for row in case.rows_split)
    plan = case.make_default_plan(entries)
    facts = case.strict_facts()
    facts["targets"] = facts["targets"][:1]
    targets = (fx.TargetBinding("A", fx.pin("A"), "pilot"),)
    template = case.strict_full_rows()[0]
    rows = [dict(template, index=i, ref=e.ref) for i, e in enumerate(entries)]
    options = dict(source_entries=entries, source_plan=plan, targets=targets,
                   references={key: fx.LABELS["frame-2"] for key in frames},
                   profile_headers={"A": case.headers["A"]}, expected_replay_facts=facts)

    def project(n):
        stream = fx.ProjectedStream(iter(rows[:n]), plan_sha256=plan.sha256,
                                    expected_replay_facts=facts,
                                    expected_refs=[e.ref for e in entries[:n]])
        compact = list(stream)
        return compact, stream.terminal, stream.replay_receipt

    compact, terminal, full = project(10)
    reader = fx.PinnedReader(terminal, full)
    with tempfile.TemporaryDirectory() as tmp:
        result = case.run_adapter(iter(compact), tmp, replay_terminal=reader, **options)
    test.assertEqual(result["replay_receipt"], full)
    test.assertEqual((reader.terminals, reader.receipts), (1, 1))

    def refused(data, end, receipt, reads):
        reader = fx.PinnedReader(end, receipt)
        consumed = []
        with tempfile.TemporaryDirectory() as tmp:
            case.assert_refused_clean(fx.counting_rows(data, consumed), tmp,
                                      replay_terminal=reader, **options)
        test.assertEqual(len(consumed), len(data))
        test.assertEqual((reader.terminals, reader.receipts), (1, reads))

    if witness is not None:
        refused(compact, terminal, witness, 1)
        return

    short, end, receipt = project(5)
    test.assertEqual(short, compact[:5])
    test.assertEqual(end, dict(end=plan.sha256, rows=5, by_target={"0": 5},
                               sequence_sha256=short[-1]["seq"]))
    test.assertEqual(receipt["refs_sha256"], fx.pod_digest([e.ref for e in entries[:5]]))
    # Same original plan, valid shape, chain, target facts and signature.
    # Change only the independently expected coverage at the receipt gate.
    checked = fx.scoring._replay_terminal_copy(end, plan.sha256)
    args = (fx.scoring._replay_facts_copy(facts), checked, targets)
    validate = fx.scoring._replay_receipt_copy
    test.assertEqual(validate(receipt, plan.sha256, entries[:5], *args), receipt)
    with test.assertRaises(fx.PodScoringError):
        validate(receipt, plan.sha256, entries, *args)

    # A short terminal fails before receipt lookup. With the full stream
    # the scorer actually reads and rejects the genuine five-frame receipt.
    refused(short, end, receipt, 0)
    refused(compact, terminal, receipt, 1)
    # Isolate refs alone: recompute the receipt digest so a stale signature
    # cannot cause refusal.
    core = {k: v for k, v in full.items() if k != "receipt_sha256"}
    core["refs_sha256"] = receipt["refs_sha256"]
    refused(compact, terminal, dict(core, receipt_sha256=fx.pod_digest(core)), 1)


def _exercise(test, root):
    from audit import cohort_benchmark
    from manager.optimizer_contract import digest, profile_digest
    from Scripts.inference_plan import file_digest
    from wdv3_server import replay
    from wdv3_server.archive_stream import PodRecords
    from wdv3_server.replay_projection import ReplayProjectionError

    fixture = benchmark.fixture
    spec = fixture._load_spec(root)
    bindings = tuple(map(tuple, json.loads((root / "bindings.json").read_text("utf-8"))))
    target = json.loads((root / "target.json").read_text("utf-8"))
    receipt = json.loads((root / "receipt.json").read_text("utf-8"))
    archive = root / "archive.v2"
    keys = [key for _, key, _ in bindings]
    cell = dict(mode="reuse_only", size=5, frames=keys[:5],
                profile="A", profile_sha256=profile_digest(target))
    facts = dict(filter_version=file_digest(fixture.REPO_ROOT / "comfy_evidence.py"),
                 targets=[dict(profile_name="A", profile_sha256=profile_digest(target),
                               weights=dict(wd=fixture._pin("wd-weights"), detectors={}))])
    pins = prefix.ReplayPins(digest(cell), spec.plan.sha256, digest(receipt), bindings, facts)
    inputs = dict(cell=cell, pins=pins, archive=archive, spec=spec, target=target,
                  vocabulary=root / "vocabulary.csv", receipt=receipt,
                  admit=lambda n: test.assertGreaterEqual(n, 0))

    def measure(**changes):
        return prefix.measure(**{**inputs, **changes})

    # Distinguish mandatory archived-profile reproduction from target work.
    # Each invocation must reread the entire source, including the last frame.
    ops = replay._ops()
    scan = replay._frame_entries
    records = PodRecords.records
    emit = replay._emit
    events = []
    emitted = []

    def traced_emit(*args):
        for row in emit(*args):
            test.assertLess(len(emitted), 5, "sixth target requested")
            emitted.append(row)
            yield row

    def traced_records(*args, **kwargs):
        events.append("read")
        yield from records(*args, **kwargs)
        events.append("eof")

    def traced_scan(frame, *args):
        events.append(frame["index"])
        return scan(frame, *args)

    ready = (10, 11, 14, 18, 19)
    for _ in range(2):
        events.clear()
        emitted.clear()
        ticks = iter(n * 10**9 for n in (1, 2, 8, *ready, 23))

        def clock():
            events.append(("clock", filters.call_count))
            return next(ticks)

        with patch.object(ops, "apply_filters", wraps=ops.apply_filters) as filters, \
                patch.object(PodRecords, "records", traced_records), \
                patch.object(replay, "_frame_entries", traced_scan), \
                patch.object(replay, "_emit", traced_emit), \
                patch.object(prefix, "monotonic_ns", clock):
            evidence = measure()
        test.assertEqual(events, [("clock", 0), ("clock", 0), "read", "eof",
                                  *range(10), ("clock", 10), ("clock", 11), ("clock", 12),
                                  ("clock", 13), ("clock", 14), ("clock", 15), ("clock", 15)])
        test.assertEqual(filters.call_count, 15)
        test.assertEqual([(r["index"], r["ref"], r["target"]) for r in emitted],
                         [(i, bindings[i][0], 0) for i in range(5)])
        test.assertEqual(set(evidence), {"observation", "benchmark_witness"})
        observation = evidence["observation"]
        test.assertEqual(list(observation["captions"].items()),
                         [(keys[i], t * 10**9) for i, t in enumerate(ready)])
        test.assertEqual(observation["captions"][keys[4]] - observation["start_ns"], 18 * 10**9)
        test.assertEqual(observation["end_ns"], 23 * 10**9)
        result = cohort_benchmark._result(cell, observation)
        test.assertEqual((result["first_s"], result["wall_s"], result["calls"]), (9, 22, 0))
        test.assertEqual(result["gaps"], dict.fromkeys(
            cohort_benchmark.report.EXTRA.keys() - {"calls"}, "not_recorded"))
        witness = evidence["benchmark_witness"]
        test.assertEqual(witness["verification_ns"], 6 * 10**9)
        test.assertEqual(witness["schema"], "cohort-benchmark-prefix-v1")
        test.assertEqual(witness["full_frames"], 10)
        test.assertEqual(witness["prefix_frames"], 5)
        test.assertEqual(witness["full_mapping_sha256"], digest(bindings))
        test.assertEqual(witness["source_plan_sha256"], spec.plan.sha256)
        test.assertEqual(witness["archive_receipt_sha256"], digest(receipt))
        test.assertEqual(witness["cell_sha256"], digest(cell))
        test.assertEqual(witness["observation_sha256"], digest(observation))
        test.assertEqual(witness["target_facts_sha256"], digest(facts))
        test.assertEqual(witness["prefix_refs_sha256"], digest([b[0] for b in bindings[:5]]))
        test.assertEqual(witness["prefix_sequence_sha256"], _expected_sequence(pins, emitted))
        test.assertFalse(fixture._torch_loaded_real())

    (root / "witness.json").write_text(json.dumps(witness), encoding="utf-8")
    with patch.object(prefix, "monotonic_ns", side_effect=[1, 2, 8, 10, 14, 13, 18, 19, 23]), \
            test.assertRaises(ValueError):
        measure()
    for invalid in (dict(cell, frames=keys[1:6]), dict(cell, mode="warm"),
                    dict(cell, size=True, frames=keys[:1]), dict(cell, size=10, frames=keys),
                    dict(cell, size=50, frames=[])):
        with test.assertRaises(ValueError):
            measure(cell=invalid, pins=replace(pins, cell_sha256=digest(invalid)))
    ref, key, image = bindings[-1]
    for invalid in (replace(pins, cell_sha256=digest("other")),
                    replace(pins, plan_sha256=digest("other")),
                    replace(pins, archive_receipt_sha256=digest("other")),
                    replace(pins, frames=bindings[:5]),
                    replace(pins, frames=bindings[:-1] + ((ref, key, digest("other")),)),
                    replace(pins, frames=bindings[:-1] + ((ref, keys[0], image),)),
                    replace(pins, expected_replay_facts=dict(facts, targets=facts["targets"] * 2))):
        with patch.object(prefix, "monotonic_ns") as timer, test.assertRaises(ValueError):
            measure(pins=invalid)
        timer.assert_not_called()
    wrong = dict(facts["targets"][0], weights=dict(wd=digest("other"), detectors={}))
    for bad in (dict(facts, filter_version=digest("other")), dict(facts, targets=[wrong])):
        with test.assertRaises(ReplayProjectionError):
            measure(pins=replace(pins, expected_replay_facts=bad))

    def missing_last(frame, *args):
        if frame["index"] == 9:
            return [{"index": 9, "kind": "wd_crop"}]
        return scan(frame, *args)

    def failed_eof(*args, **kwargs):
        yield from records(*args, **kwargs)
        raise ValueError("late transport refusal")

    with patch.object(replay, "_emit") as blocked_emit:
        with patch.object(replay, "_frame_entries", missing_last), \
                test.assertRaises(replay.MissingCrops):
            measure()
        with patch.object(PodRecords, "records", failed_eof), test.assertRaises(ValueError):
            measure()
        wrong = dict(receipt, sha256=digest("other archive"))
        with test.assertRaises(ValueError):
            measure(receipt=wrong, pins=replace(pins, archive_receipt_sha256=digest(wrong)))
        blocked_emit.assert_not_called()

    def invalid_row(*args):
        for row in emit(*args):
            yield dict(row, model_calls=1)

    def failed_close(*args):
        try:
            yield from emit(*args)
        finally:
            raise RuntimeError("close failed")

    def empty(*args):
        yield from ()

    def damaged(kind):
        def rows(*args):
            source = emit(*args)
            yield next(source)
            yield next(source)
            if kind == "truncated":
                return
            if kind == "failure":
                raise RuntimeError("interrupted after two rows")
            third = next(source)
            if kind == "swapped":
                yield next(source)
                yield third
            elif kind == "duplicate":
                yield third
                yield third
            elif kind == "ref":
                yield dict(third, ref=bindings[9][0])
            yield from source
        return rows

    for broken in (invalid_row, empty, damaged("swapped"), damaged("duplicate"),
                   damaged("ref"), damaged("truncated"), damaged("failure")):
        with patch.object(replay, "_emit", broken), test.assertRaises(ReplayProjectionError):
            measure()
    with patch.object(replay, "_emit", failed_close), test.assertRaises(RuntimeError):
        measure()


if __name__ == "__main__" and sys.argv[1:2] == ["--executor"]:
    with _without_models(producer=True):
        _exercise(unittest.TestCase(), Path(sys.argv[2]))
