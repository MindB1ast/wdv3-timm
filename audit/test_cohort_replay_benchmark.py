"""Synthetic V2 archive, stock replay and strict projection, off Manager."""
from dataclasses import asdict, replace
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from audit import cohort_replay_benchmark as benchmark
from audit import test_pod_archive_to_history as fixture
from audit.test_pod_clean_replay import _without_models
from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal


class ReplayBenchmark(unittest.TestCase):
    def test_exact_archive(self):
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            self.skipTest(error.reason)
        # Manager owns the catalog imports. Only the two children need the
        # filter stack; prefer the current interpreter in a combined venv.
        python = sys.executable
        if not all(find_spec(name) is not None for name in ("simple_parsing", "numpy", "PIL")):
            python = fixture._phase_python("replay")
        with tempfile.TemporaryDirectory() as directory:
            with _without_models():
                _prepare(Path(directory))
            for args in (("audit.test_pod_archive_to_history", "--phase", "producer"),
                         ("audit.test_cohort_replay_benchmark", "--executor")):
                worker = subprocess.run(
                    [python, "-B", "-m", *args, directory], cwd=fixture.REPO_ROOT,
                    capture_output=True, text=True, timeout=600)
                self.assertEqual(worker.returncode, 0, worker.stderr[-4000:])


def _prepare(root):
    from audit.test_pod_scoring_catalog import VOCAB_CSV, VOCAB_PIN
    from manager.optimizer_contract import digest
    from wdv3_server.contract import PROTOCOL, Plan, digest as plan_digest
    from wdv3_server.inference import Inference
    from wdv3_server.manifest import LIMITS, Original, schedule

    bindings = tuple((f"{i:032x}", f"{100-i}.png", digest(i)) for i in range(5))
    entries = tuple(Original(ref, image, 80, "png", 2, 1) for ref, _, image in bindings)
    profiles = (fixture._target_profile("E"),)
    plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", digest("split"),
                tuple(e.commitment for e in entries), schedule(entries),
                plan_digest(profiles), LIMITS, digest("versions"), VOCAB_PIN)
    spec = Inference(plan, entries, profiles)
    (root / "spec.json").write_text(json.dumps(asdict(spec)), encoding="utf-8")
    (root / "vocabulary.csv").write_bytes(VOCAB_CSV)
    (root / "bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
    (root / "target.json").write_text(json.dumps(fixture._target_profile("A")), encoding="utf-8")


def _exercise(test, root):
    from audit import cohort_benchmark
    from manager.optimizer_contract import digest, profile_digest
    from Scripts.inference_plan import file_digest
    from wdv3_server import replay
    from wdv3_server.replay_projection import ProjectedStream, ReplayProjectionError

    spec = fixture._load_spec(root)
    plan, entries, profiles = spec.plan, spec.entries, spec.profiles
    bindings = tuple(map(tuple, json.loads((root / "bindings.json").read_text("utf-8"))))
    target = json.loads((root / "target.json").read_text("utf-8"))
    vocabulary = root / "vocabulary.csv"
    receipt = json.loads((root / "receipt.json").read_text("utf-8"))
    archive = root / "archive.v2"
    frames = [key for _, key, _ in bindings]
    cell = dict(mode="reuse_only", size=5, frames=frames,
                profile="A", profile_sha256=profile_digest(target))
    facts = dict(filter_version=file_digest(fixture.REPO_ROOT / "comfy_evidence.py"),
                 targets=[dict(profile_name="A", profile_sha256=profile_digest(target),
                               weights=dict(wd=fixture._pin("wd-weights"), detectors={}))])
    pins = benchmark.ReplayPins(digest(cell), plan.sha256, digest(receipt), bindings, facts)
    inputs = dict(cell=cell, pins=pins, archive=archive, spec=spec, target=target,
                  vocabulary=vocabulary, receipt=receipt, admit=lambda n: test.assertGreaterEqual(n, 0))

    def measure(**changes):
        return benchmark.measure(**{**inputs, **changes})

    # The first clock read must precede opening the archive. The final
    # clock read must follow the actual deferred receipt, not the last yield.
    ticks = []
    received = []
    emit = replay._emit
    yields = []
    receipt_getter = ProjectedStream.replay_receipt.fget

    def track_emit(*args):
        for item in emit(*args):
            before = len(ticks)
            yield item
            # The consumer must timestamp this frame before requesting another.
            yields.append((item["index"], before, len(ticks)))

    def verified(stream):
        result = receipt_getter(stream)
        received.append(len(ticks))
        return result

    def clock():
        ticks.append((len(ticks) + 1) * 10**9)
        return ticks[-1]

    opened = []
    original_open = Path.open

    def track_open(path, *args, **kwargs):
        if path == archive:
            opened.append(len(ticks))
        return original_open(path, *args, **kwargs)

    with patch.object(benchmark, "monotonic_ns", clock), \
            patch.object(replay, "_emit", track_emit), \
            patch.object(Path, "open", track_open), \
            patch.object(ProjectedStream, "replay_receipt", property(verified)):
        evidence = measure()
    test.assertEqual(opened, [1])
    test.assertEqual(yields, [(i, i + 1, i + 2) for i in range(len(frames))])
    test.assertEqual(received, [6])
    row = evidence["observation"]
    test.assertEqual(list(row["captions"].items()), list(zip(frames, ticks[1:-1], strict=True)))
    result = cohort_benchmark._result(cell, row)
    test.assertEqual((result["first_s"], result["wall_s"], result["calls"]), (1, 6, 0))
    test.assertEqual(result["gaps"], dict.fromkeys(
        cohort_benchmark.report.EXTRA.keys() - {"calls"}, "not_recorded"))
    verified_receipt = evidence["replay_receipt"]
    test.assertEqual(verified_receipt["refs_sha256"], digest([e.ref for e in entries]))
    test.assertEqual(verified_receipt["by_target"], {"0": 5})
    test.assertEqual(verified_receipt["model_calls"], 0)
    test.assertFalse(fixture._torch_loaded_real())

    short = dict(cell, size=1, frames=frames[:1])
    with test.assertRaises(ValueError):
        measure(cell=short, pins=replace(pins, cell_sha256=digest(short), frames=bindings[:1]))
    with test.assertRaises(ValueError):
        measure(target=profiles[0])
    with test.assertRaises(ValueError):
        measure(pins=replace(pins, expected_replay_facts=dict(facts, targets=facts["targets"] * 2)))
    with test.assertRaises(ValueError):
        measure(pins=replace(pins, frames=tuple(
            (ref, key, image) for (ref, _, image), key in zip(bindings, reversed(frames)))))
    ref, key, image = bindings[-1]
    for field, invalid in {
        "plan_sha256": replace(pins, plan_sha256=digest("other plan")),
        "cell_sha256": replace(pins, cell_sha256=digest("other cell")),
        "archive_receipt_sha256": replace(pins, archive_receipt_sha256=digest("other")),
        "ref": replace(pins, frames=bindings[:-1] + (("f" * 32, key, image),)),
        "image_sha256": replace(pins, frames=bindings[:-1] + ((ref, key, digest("other image")),)),
    }.items():
        with patch.object(benchmark, "monotonic_ns") as timer, test.assertRaises(ValueError, msg=field):
            measure(pins=invalid)
        timer.assert_not_called()
    with test.assertRaises(ReplayProjectionError):
        measure(pins=replace(pins, expected_replay_facts=dict(facts, filter_version=digest("other"))))

    wrong_weights = dict(facts["targets"][0], weights=dict(wd=digest("other WD"), detectors={}))
    with test.assertRaises(ReplayProjectionError):
        measure(pins=replace(pins, expected_replay_facts=dict(facts, targets=[wrong_weights])))

    def bad_last(*args):
        for row in emit(*args):
            yield dict(row, model_calls=1) if row["index"] == 4 else row

    def reordered(*args):
        yield from reversed(list(emit(*args)))

    def truncated(*args):
        yield from list(emit(*args))[:-1]

    for broken in (bad_last, reordered, truncated):
        with patch.object(replay, "_emit", broken), test.assertRaises(ReplayProjectionError):
            measure()

    def extra_row(*args):
        for item in emit(*args):
            yield item
        yield item

    def late_failure(*args):
        yield from emit(*args)
        raise RuntimeError("replay failed before EOF")

    for broken in (extra_row, late_failure):
        ticks.clear()
        with patch.object(benchmark, "monotonic_ns", clock), \
                patch.object(replay, "_emit", broken), \
                test.assertRaises(ReplayProjectionError, msg=broken.__name__):
            measure()
        # All five frames were ready, but neither a receipt nor an end time is valid.
        test.assertEqual(len(ticks), 1 + len(frames))

    raw = archive.read_bytes()
    archive.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with test.assertRaises(ValueError):
        measure()


if __name__ == "__main__" and sys.argv[1:2] == ["--executor"]:
    # Use the clean-replay ML import/call guard with metadata validation enabled.
    with _without_models(producer=True):
        _exercise(unittest.TestCase(), Path(sys.argv[2]))
