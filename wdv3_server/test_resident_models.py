"""Synthetic resident-model tests: fake calculators count loads/inferences.

No weights are loaded, no torch, no GPU: fake WD/YOLO objects record
``to(device)`` calls, and a tracker records every loader invocation
exactly where the real PersistentCalculator would load (lazy first
use). Two different plans (series) reuse one ResidentModels.
"""
import hashlib
import inspect
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import resident_models as resident_module
from .resident_models import ResidentModels


def sha(data):
    return hashlib.sha256(data).hexdigest()


_OPTIONAL_DEPS = frozenset({
    "simple_parsing", "torch", "PIL", "fastapi", "starlette", "uvicorn",
    "httpx", "timm", "ultralytics", "transformers", "psutil",
    "huggingface_hub", "safetensors", "numpy", "pydantic", "anyio",
    "click", "idna", "h11",
})


def _is_optional_import(exc):
    """True only for a genuinely missing known-optional package.

    Internal ImportErrors (cannot-import-name inside our own modules,
    name=None, or a wdv3_server/Scripts module) are real failures,
    never a skip.
    """
    if not isinstance(exc, ModuleNotFoundError):
        return False
    name = getattr(exc, "name", None)
    return bool(name) and name.split(".")[0] in _OPTIONAL_DEPS


class FakeModel:
    def __init__(self, name):
        self.name = name
        self.device = "cpu"
        self.to_calls = []
        self.predictor = SimpleNamespace(results=[], batch=None)

    def to(self, device):
        self.device = device
        self.to_calls.append(device)
        return self


class FakeWD:
    def __init__(self):
        self.model = FakeModel("wd")


class FakeCalc:
    """Mimics the PersistentCalculator attribute/counter contract."""

    def __init__(self, tracker, wd_identity, wd_path, sources):
        self.tracker = tracker
        self.inference = {
            "wd": {"identity": wd_identity, "files": {"weights": str(wd_path)}},
            "sources": [dict(name=name,
                             model={"identity": identity,
                                    "local_path": str(path),
                                    "files": {"weights": str(path)}})
                        for name, identity, path in sources]}
        self.wd = None
        self.models = {}
        self.block = None  # optional (entered, release) Events inside simulate
        self.counters = dict(wd_load=0, wd_inference=0, yolo_load=0,
                             yolo_inference=0, sam_inference=0)

    def simulate(self, images=2, fail=False):
        if self.wd is None:
            self.tracker["wd"] += 1
            self.wd = FakeWD()
            self.counters["wd_load"] += 1
        self.wd.model.to("cuda")
        self.counters["wd_inference"] += images if type(images) is int else len(images)
        self.wd.model.to("cpu")
        if self.block is not None:  # deterministic mid-calculate pause
            entered, release = self.block
            entered.set()
            release.wait(10)
        for source in self.inference["sources"]:
            path = source["model"]["local_path"]
            if path not in self.models:
                self.tracker["yolo"] += 1
                self.models[path] = FakeModel(source["name"])
                self.counters["yolo_load"] += 1
            model = self.models[path]
            model.to("cuda")
            self.counters["yolo_inference"] += 1
            model.to("cpu")
            frame = images[0] if isinstance(images, (list, tuple)) else "frame"
            model.predictor.results = [dict(orig_img=frame, boxes=[1, 2])]
            model.predictor.batch = ["sentinel-batch"]
        if fail:
            raise RuntimeError("synthetic mid-portion failure")

    def close(self):  # mirrors PersistentCalculator.close: park, keep refs
        if self.wd is not None:
            self.wd.model.to("cpu")
        for model in self.models.values():
            model.to("cpu")


class ResidentModelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = {}
        for name, size in (("wd-a", 100), ("wd-b", 200),
                           ("person", 50), ("face", 60)):
            path = self.root / f"{name}.bin"
            path.write_bytes(b"x" * size)
            self.files[name] = path
        self.tracker = dict(wd=0, yolo=0)

    def identity(self, name):
        digest = sha(self.files[name].read_bytes())
        return dict(weights_sha256=digest, files={"weights": digest})

    def sources(self, *names):
        return [(n, self.identity(n), self.files[n]) for n in names]

    def series(self, wd_name, source_names=("person", "face")):
        return [FakeCalc(self.tracker, self.identity(wd_name),
                         self.files[wd_name], self.sources(*source_names))
                for _ in range(2)]

    def run_portion(self, resident, series, role="tag"):
        resident.begin_portion(series, role=role, device=resident.device)
        for calc in series:  # mirrors _series: calc.wd = series[0].wd
            calc.wd = series[0].wd
            calc.simulate(images=2)
        for calc in series:  # production closes calcs before end_portion
            calc.close()
        return resident.end_portion(series)

    def test_two_plans_reuse_without_reload_and_parked_on_cpu(self):
        resident = ResidentModels(role="tag", device="cuda")
        first = self.series("wd-a")
        summary = self.run_portion(resident, first)
        self.assertEqual((self.tracker["wd"], self.tracker["yolo"]), (1, 2))
        self.assertEqual(summary["wd_loads"], 1)
        wd_obj = first[0].wd
        yolo_obj = first[0].models[str(self.files["person"])]
        # Parked on CPU between portions, still resident (same objects).
        self.assertEqual(wd_obj.model.device, "cpu")
        second = self.series("wd-a")  # a different plan, same identities
        self.run_portion(resident, second)
        self.assertIs(second[0].wd, wd_obj)
        self.assertIs(second[0].models[str(self.files["person"])], yolo_obj)
        self.assertEqual((self.tracker["wd"], self.tracker["yolo"]), (1, 2),
                         "no file re-read / reload on the second plan")
        self.assertEqual(wd_obj.model.device, "cpu")  # not left on GPU
        snap = resident.snapshot()
        self.assertEqual(snap["totals"]["wd_loads"], 1)
        self.assertEqual(snap["totals"]["yolo_loads"], 2)
        self.assertEqual(snap["totals"]["wd_inferences"], 8)
        self.assertEqual(snap["totals"]["yolo_inferences"], 8)
        self.assertEqual(snap["totals"]["portions"], 2)
        self.assertEqual(len(snap["entries"]), 3)
        json.dumps(snap)  # serializable, no job objects

    def test_changed_weights_identity_evicts_lru_within_limit(self):
        resident = ResidentModels(role="tag", device="cuda", max_entries=2)
        self.run_portion(resident, self.series("wd-a", ("person",)))
        old_wd = resident.snapshot()["entries"]
        self.run_portion(resident, self.series("wd-b", ("person",)))
        self.assertEqual(self.tracker["wd"], 2)  # changed bytes: new load
        snap = resident.snapshot()
        self.assertEqual(len(snap["entries"]), 2)
        self.assertGreaterEqual(snap["evictions"], 1)
        kinds = sorted(e["kind"] for e in snap["entries"])
        self.assertEqual(kinds, ["wd", "yolo"])

    def test_role_device_and_missing_identity_refused_before_use(self):
        resident = ResidentModels(role="tag", device="cuda")
        calc = self.series("wd-a")[0]
        with self.assertRaises(ValueError):
            resident.begin_portion([calc], role="search", device="cuda")
        with self.assertRaises(ValueError):
            resident.begin_portion([calc], role="tag", device="cpu")
        calc.inference["wd"] = {"identity": None, "files": {}}
        with self.assertRaises(ValueError):
            resident.begin_portion([calc], role="tag", device="cuda")
        self.assertIsNone(calc.wd)
        self.assertEqual(self.tracker["wd"], 0)

    def test_abort_releases_without_capture_and_counts_honestly(self):
        resident = ResidentModels(role="tag", device="cuda")
        series = self.series("wd-a", ("person",))
        resident.begin_portion(series, role="tag", device="cuda")
        series[0].wd = series[0].wd
        with self.assertRaises(RuntimeError):
            series[0].simulate(images=2, fail=True)
        series[0].close()
        resident.abort_portion(series)
        snap = resident.snapshot()
        self.assertEqual(snap["entries"], [])  # nothing captured on failure
        self.assertEqual(snap["totals"]["aborted"], 1)
        self.assertEqual(snap["totals"]["wd_loads"], 1)  # load did happen
        self.assertEqual(self.tracker["wd"], 1)
        self.run_portion(resident, self.series("wd-a", ("person",)))
        self.assertEqual(self.tracker["wd"], 2)  # honest reload after abort
        self.assertEqual(len(resident.snapshot()["entries"]), 2)

    def test_close_parks_drops_and_refuses_reuse(self):
        resident = ResidentModels(role="tag", device="cuda")
        series = self.series("wd-a", ("person",))
        self.run_portion(resident, series)
        wd_model = series[0].wd.model
        resident.close()
        resident.close()  # idempotent
        self.assertEqual(wd_model.device, "cpu")
        self.assertEqual(wd_model.to_calls[-1], "cpu")
        snap = resident.snapshot()
        self.assertTrue(snap["closed"])
        self.assertEqual(snap["entries"], [])
        with self.assertRaises(ValueError):
            resident.begin_portion(self.series("wd-a", ("person",)),
                                   role="tag", device="cuda")

    def test_no_images_scores_or_calculators_retained(self):
        resident = ResidentModels(role="tag", device="cuda")
        series = self.series("wd-a", ("person",))
        resident.begin_portion(series, role="tag", device="cuda")
        series[0].simulate(images=["SENTINEL-IMAGE"])
        resident.end_portion(series)
        self.assertIsNone(resident._active)
        self.assertFalse(any(isinstance(v, FakeCalc)
                             for v in vars(resident).values()))
        self.assertNotIn("SENTINEL-IMAGE", json.dumps(resident.snapshot()))
        self.assertNotIn("SENTINEL-IMAGE", repr(vars(resident)))

    def test_yolo_path_replaced_file_is_not_reused_under_new_identity(self):
        resident = ResidentModels(role="tag", device="cuda")
        first = self.series("wd-a", ("person",))
        self.run_portion(resident, first)
        self.assertEqual(len(resident.snapshot()["entries"]), 2)
        path = self.files["person"]
        old_obj = first[0].models[str(path)]
        first_obj_tracker = self.tracker["yolo"]
        path.write_bytes(b"y" * 50)  # same path, changed bytes/identity
        series = self.series("wd-a", ("person",))
        resident.begin_portion(series, role="tag", device="cuda")
        self.assertNotIn(str(path), series[0].models)  # old A not handed out
        series[0].simulate(images=1)
        resident.end_portion(series)
        self.assertEqual(self.tracker["yolo"], first_obj_tracker + 1)
        self.assertIsNot(series[0].models[str(path)], old_obj)

    def test_within_plan_same_path_conflicting_identities_refused(self):
        resident = ResidentModels(role="tag", device="cuda")
        one = self.series("wd-a", ("person",))[0]
        two = self.series("wd-a", ("person",))[0]
        two.inference["sources"][0]["model"]["identity"] = dict(
            weights_sha256=sha(b"other"), files={"weights": sha(b"other")})
        with self.assertRaises(ValueError):
            resident.begin_portion([one, two], role="tag", device="cuda")
        self.assertFalse(resident.snapshot()["active"])

    def test_abort_new_yolo_sentinel_scrubbed_and_not_retained(self):
        resident = ResidentModels(role="tag", device="cuda")
        series = self.series("wd-a", ("person",))
        resident.begin_portion(series, role="tag", device="cuda")
        with self.assertRaises(RuntimeError):
            series[0].simulate(images=["SENTINEL-FRAME"], fail=True)
        model = series[0].models[str(self.files["person"])]
        self.assertEqual(model.predictor.results[0]["orig_img"], "SENTINEL-FRAME")
        series[0].close()
        resident.abort_portion(series)
        self.assertEqual(model.predictor.results, [])
        self.assertIsNone(model.predictor.batch)
        self.assertEqual(model.device, "cpu")

        def deep_contains(obj, needle, seen=None):
            seen = set() if seen is None else seen
            if id(obj) in seen:
                return False
            seen.add(id(obj))
            if obj == needle:
                return True
            if isinstance(obj, dict):
                return any(deep_contains(v, needle, seen) for v in obj.values())
            if isinstance(obj, (list, tuple, set)):
                return any(deep_contains(v, needle, seen) for v in obj)
            if hasattr(obj, "__dict__"):
                return deep_contains(vars(obj), needle, seen)
            return False

        self.assertFalse(deep_contains(vars(resident), "SENTINEL-FRAME"))
        self.assertFalse(deep_contains(vars(resident), "sentinel-batch"))
        self.assertEqual(resident.snapshot()["entries"], [])
        self.assertIsNone(resident.abort_open_portion(series))  # idempotent

    def test_capture_failure_rolls_back_atomically_then_next_portion(self):
        resident = ResidentModels(role="tag", device="cuda")
        self.run_portion(resident, self.series("wd-a", ("person",)))
        before = resident.snapshot()
        series = self.series("wd-a", ("person", "face"))
        resident.begin_portion(series, role="tag", device="cuda")
        for calc in series:
            calc.wd = series[0].wd
            calc.simulate(images=2)
        for calc in series:  # production closes before end_portion
            calc.close()
        real_capture = resident._capture
        calls = [0]

        def flaky(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 2:  # inside the second capture (first YOLO)
                raise RuntimeError("injected capture failure")
            return real_capture(*args, **kwargs)

        with patch.object(resident, "_capture", flaky):
            with self.assertRaises(RuntimeError):
                resident.end_portion(series)
        after = resident.snapshot()
        self.assertEqual(after["entries"], before["entries"])  # cache unchanged
        self.assertFalse(after["active"])                      # portion reset
        # Work already done is counted exactly once, separately from
        # successful portions: face load + this portion's inferences.
        self.assertEqual(after["totals"]["portions"], before["totals"]["portions"])
        self.assertEqual(after["totals"]["aborted"], before["totals"]["aborted"])
        self.assertEqual(after["totals"]["capture_failed"],
                         before["totals"]["capture_failed"] + 1)
        self.assertEqual(after["totals"]["yolo_loads"],
                         before["totals"]["yolo_loads"] + 1)  # face really loaded
        self.assertEqual(after["totals"]["wd_inferences"],
                         before["totals"]["wd_inferences"] + 4)
        self.assertEqual(after["totals"]["yolo_inferences"],
                         before["totals"]["yolo_inferences"] + 4)
        self.assertEqual(self.tracker["yolo"], 2)  # person + face (failed)
        # Retry with a new WD identity: face loads again (the failed
        # capture kept nothing), and the new WD inserts on success.
        self.run_portion(resident, self.series("wd-b", ("person", "face")))
        self.assertEqual(self.tracker["yolo"], 3)  # second actual face load
        self.assertEqual(self.tracker["wd"], 2)    # wd-a + wd-b
        snap = resident.snapshot()
        self.assertEqual(sum(e["kind"] == "yolo" for e in snap["entries"]), 2)
        self.assertEqual(sum(e["kind"] == "wd" for e in snap["entries"]), 2)
        self.assertEqual(snap["totals"]["portions"], before["totals"]["portions"] + 1)
        self.assertEqual(snap["totals"]["capture_failed"],
                         before["totals"]["capture_failed"] + 1)
        self.assertEqual(snap["totals"]["yolo_loads"],
                         before["totals"]["yolo_loads"] + 2)

    def test_begin_failure_leaves_no_active_and_no_eviction(self):
        resident = ResidentModels(role="tag", device="cuda", max_entries=1)
        self.run_portion(resident, self.series("wd-a", ()))
        before = resident.snapshot()
        calc = self.series("wd-b", ())[0]
        calc.inference["wd"] = {"identity": None, "files": {}}
        with self.assertRaises(ValueError):
            resident.begin_portion([calc], role="tag", device="cuda")
        after = resident.snapshot()
        self.assertFalse(after["active"])
        self.assertEqual(after["entries"], before["entries"])
        self.assertEqual(after["evictions"], 0)

    def test_byte_limit_refuses_without_evicting(self):
        resident = ResidentModels(role="tag", device="cuda", max_bytes=150)
        self.run_portion(resident, self.series("wd-a", ("person",)))  # 100+50
        before = resident.snapshot()
        with self.assertRaises(ValueError):
            resident.begin_portion(self.series("wd-b", ("person",)),
                                   role="tag", device="cuda")
        after = resident.snapshot()
        self.assertEqual(after["entries"], before["entries"])
        self.assertEqual(after["evictions"], 0)
        self.assertFalse(after["active"])

    def test_partial_yolo_loads_person_then_person_face(self):
        resident = ResidentModels(role="tag", device="cuda")
        first = self.run_portion(resident, self.series("wd-a", ("person",)))
        self.assertEqual(first["yolo_loads"], 1)
        self.assertEqual(self.tracker["yolo"], 1)
        second = self.run_portion(resident, self.series("wd-a", ("person", "face")))
        self.assertEqual(second["yolo_loads"], 1)  # only face is new
        self.assertEqual(self.tracker["yolo"], 2)
        snap = resident.snapshot()
        self.assertEqual(snap["totals"]["yolo_loads"], 2)
        self.assertEqual(sum(e["kind"] == "yolo" for e in snap["entries"]), 2)

    def _blocking_key(self, entered, release):
        real_key = resident_module._identity_key
        state = {"blocked": False}

        def blocking(kind, device, spec):
            if not state["blocked"]:
                state["blocked"] = True
                entered.set()
                release.wait(10)  # failsafe bound only, released by the test
            return real_key(kind, device, spec)

        return blocking

    def test_concurrent_begin_exactly_one_wins_slot(self):
        resident = ResidentModels(role="tag", device="cuda")
        first = self.series("wd-a", ("person",))[0]
        second = self.series("wd-a", ("person",))[0]
        entered, release, second_started = (threading.Event() for _ in range(3))
        outcomes = {}

        def attempt(name, calc):
            if name == "second":
                second_started.set()
            try:
                outcomes[name] = ("ok", resident.begin_portion(
                    [calc], role="tag", device="cuda"))
            except BaseException as exc:
                outcomes[name] = ("err", exc)

        with patch.object(resident_module, "_identity_key",
                          self._blocking_key(entered, release)):
            t1 = threading.Thread(target=attempt, args=("first", first))
            t1.start()
            self.assertTrue(entered.wait(10))
            t2 = threading.Thread(target=attempt, args=("second", second))
            t2.start()
            self.assertTrue(second_started.wait(10))
            release.set()
            t1.join(10)
            t2.join(10)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(outcomes["first"][0], "ok")   # held the lock first
        self.assertEqual(outcomes["second"][0], "err")  # rejected, winner kept
        self.assertIsInstance(outcomes["second"][1], ValueError)
        self.assertTrue(resident.snapshot()["active"])
        resident.end_portion([first])
        self.run_portion(resident, self.series("wd-a", ("person",)))
        self.assertEqual(resident.snapshot()["totals"]["portions"], 2)

    def test_close_races_begin_atomically(self):
        resident = ResidentModels(role="tag", device="cuda")
        calc = self.series("wd-a", ("person",))[0]
        entered, release, close_started = (threading.Event() for _ in range(3))
        outcomes = {}

        def do_begin():
            try:
                outcomes["begin"] = ("ok", resident.begin_portion(
                    [calc], role="tag", device="cuda"))
            except BaseException as exc:
                outcomes["begin"] = ("err", exc)

        def do_close():
            close_started.set()
            try:
                resident.close()
                outcomes["close"] = ("ok", None)
            except BaseException as exc:
                outcomes["close"] = ("err", exc)

        with patch.object(resident_module, "_identity_key",
                          self._blocking_key(entered, release)):
            t_begin = threading.Thread(target=do_begin)
            t_begin.start()
            self.assertTrue(entered.wait(10))
            t_close = threading.Thread(target=do_close)
            t_close.start()
            self.assertTrue(close_started.wait(10))
            release.set()
            t_begin.join(10)
            t_close.join(10)
        self.assertFalse(t_begin.is_alive() or t_close.is_alive())
        self.assertEqual(outcomes["begin"][0], "ok")
        # Strict contract: close during an active portion refuses and
        # changes nothing; the portion finishes, then close is штатный.
        self.assertEqual(outcomes["close"][0], "err")
        self.assertIsInstance(outcomes["close"][1], ValueError)
        snap = resident.snapshot()
        self.assertFalse(snap["closed"])
        self.assertTrue(snap["active"])
        resident.end_portion([calc])
        resident.close()
        resident.close()  # idempotent
        snap = resident.snapshot()
        self.assertTrue(snap["closed"])
        self.assertFalse(snap["active"])
        self.assertEqual(snap["entries"], [])
        with self.assertRaises(ValueError):
            resident.begin_portion([calc], role="tag", device="cuda")

    def test_close_during_calculate_refuses_without_parking_or_losing_deltas(self):
        resident = ResidentModels(role="tag", device="cuda")
        series = self.series("wd-a", ("person",))
        resident.begin_portion(series, role="tag", device="cuda")
        entered, release = threading.Event(), threading.Event()
        series[0].block = (entered, release)
        outcome = {}

        def run():
            try:
                series[0].wd = series[0].wd
                series[0].simulate(images=2)
                outcome["done"] = True
            except BaseException as exc:
                outcome["err"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(entered.wait(10))  # deterministically mid-calculate
        before = resident.snapshot()
        wd_model = series[0].wd.model
        calls_before = list(wd_model.to_calls)
        with self.assertRaises(ValueError):
            resident.close()
        self.assertEqual(resident.snapshot(), before)  # state/stats untouched
        self.assertEqual(wd_model.to_calls, calls_before)  # no parking move
        release.set()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome, {"done": True})
        for calc in series:
            calc.close()
        summary = resident.end_portion(series)  # deltas preserved intact
        self.assertEqual(summary["wd_loads"], 1)
        self.assertEqual(summary["wd_inferences"], 2)
        self.assertEqual(summary["yolo_loads"], 1)
        resident.close()  # штатный close after finish
        self.assertTrue(resident.snapshot()["closed"])

    def test_stale_abort_does_not_touch_current_portion(self):
        resident = ResidentModels(role="tag", device="cuda")
        first_series = self.series("wd-a", ("person",))
        self.run_portion(resident, first_series)
        second = self.series("wd-a", ("person",))
        resident.begin_portion(second, role="tag", device="cuda")
        self.assertIsNone(resident.abort_open_portion(first_series))
        self.assertTrue(resident.snapshot()["active"])
        with self.assertRaises(ValueError):
            resident.abort_portion(first_series)
        self.assertTrue(resident.snapshot()["active"])  # winner untouched
        resident.end_portion(second)
        self.assertFalse(resident.snapshot()["active"])

    def test_scrub_covers_wrapper_and_nested_predictor_without_to(self):
        from .resident_models import _release, _scrub

        inner = FakeModel("inner")
        inner.predictor.results = [dict(orig_img="INNER-FRAME")]
        inner.predictor.batch = ["inner-batch"]
        wrapper = SimpleNamespace(
            model=inner,
            predictor=SimpleNamespace(results=[dict(orig_img="WRAP-FRAME")],
                                      batch=["wrap-batch"]))
        _scrub(wrapper)
        self.assertEqual(inner.predictor.results, [])
        self.assertIsNone(inner.predictor.batch)
        self.assertEqual(wrapper.predictor.results, [])
        self.assertIsNone(wrapper.predictor.batch)
        self.assertEqual(inner.to_calls, [])  # scrub does not depend on to()
        _release(wrapper)
        self.assertEqual(inner.device, "cpu")
        self.assertEqual(inner.to_calls, ["cpu"])

    def test_inference_integration_signatures_default_to_one_shot(self):
        from . import inference

        self.assertIsNone(inspect.signature(
            inference.inference_adapter).parameters["resident"].default)
        try:
            from . import inference_core
        except ImportError as exc:  # optional Scripts deps absent in light envs
            if not _is_optional_import(exc):
                raise
            self.skipTest(f"inference_core unavailable here: {exc}")
        self.assertIsNone(inspect.signature(
            inference_core.calculators).parameters["resident"].default)


class ResidentIntegrationTest(unittest.TestCase):
    """Real execute/_series with injected failures at the ownership seams.

    Runs only where the inference stack imports (`.venv`); skipped
    elsewhere. Hooks replace model forwards only -- calculators,
    journal-free adapter, _series and resident are the real code.
    """

    @classmethod
    def setUpClass(cls):
        # Reserve preflight before any heavy import; only the known
        # reserve refusal (or a missing monitor module) may skip --
        # every other failure surfaces as a test error, never hidden.
        try:
            from Scripts.low_ram_monitor import (REASON_RESERVE, LowRamMonitor,
                                                 LowRamRefusal)
        except ImportError as exc:
            if not _is_optional_import(exc):
                raise
            raise unittest.SkipTest(f"optional dependency missing: {exc}")
        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as exc:
            if exc.reason != REASON_RESERVE:
                raise
            raise unittest.SkipTest(f"insufficient reserve: {exc}")
        try:
            from wdv3_server import inference as inf
            from wdv3_server import inference_core as core
        except ImportError as exc:  # known optional stack deps only
            if not _is_optional_import(exc):
                raise  # internal ImportError: a real failure, not a skip
            raise unittest.SkipTest(f"optional dependency missing: {exc}")

        cls.inf, cls.core = inf, core
        cls.enterClassContext(patch.dict(sys.modules, {
            "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=None),
            "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=None),
            "torch": None,
        }))

    def setUp(self):
        import io as _io
        from PIL import Image
        from Scripts import optimizer_executor

        self.io = _io
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        wd = self.root / "wd"
        wd.mkdir()
        (wd / "model.safetensors").write_bytes(b"fixture")
        csv_bytes = b"name,category\nbow,0\nlow,0\nhero,4\nsafe,9\n"
        (wd / "selected_tags.csv").write_bytes(csv_bytes)
        self.settings = dict(device="cuda", wd_models={"vit": wd},
                             yolo_models={})
        detectors = []
        for name in ("person", "face"):
            path = self.root / f"{name}.pt"
            path.write_text(name)
            self.settings["yolo_models"][path.name] = path
            detectors.append(dict(name=name, model_path=path.name, classes=[0],
                                  kind="yolo", confidence=.3))
        self.profile = dict(schema_version=1, name="ready",
                            tagger=dict(model="vit"), detectors=detectors,
                            full=dict(gen_threshold=.6, char_threshold=.7))
        self.enterContext(patch.object(optimizer_executor, "_preflight_wd",
            return_value=(dict(model_id="vit", local_path=str(wd),
                               compute=dict(device="cuda"),
                               files={"weights": str(wd / "model.safetensors"),
                                      "selected_tags.csv": str(wd / "selected_tags.csv")}),
                          dict(general={"bow", "low"}, character={"hero"},
                               ratings={"safe"}))))
        self.hooks = dict(
            wd=Mock(side_effect=lambda images: [
                dict(general=dict(bow=.8, low=.01), character=dict(hero=.75),
                     ratings=dict(safe=.94)) for _ in images]),
            yolo=Mock(side_effect=lambda im, src: dict(regions=[dict(
                bbox=[0, 1, 8, 8], class_id=0, confidence=.92)])))
        image_path = self.root / "image.png"
        with Image.new("RGBA", (10, 10), "green") as im:
            im.save(image_path)
        self.data = image_path.read_bytes()
        from wdv3_server.archive_stream import V2
        from wdv3_server.contract import PROTOCOL, digest as contract_digest
        from wdv3_server.contract import Plan
        from wdv3_server.manifest import LIMITS, Memory, Original
        from wdv3_server.inference import Inference, inference_adapter, version_pin
        self.entry = Original("a" * 32, hashlib.sha256(self.data).hexdigest(),
                              len(self.data), "png", 10, 10)
        self.workspace = Memory(1000, 1000)
        self.plan = Plan(PROTOCOL, "a" * 32, 1, "tag", "ordinary", None,
                         (self.entry.commitment,), (1,),
                         contract_digest([self.profile]), LIMITS,
                         version_pin(self.settings, self.workspace, schema=V2),
                         hashlib.sha256(csv_bytes).hexdigest())
        spec = Inference(self.plan, (self.entry,), (self.profile,))
        self.resident = ResidentModels(role="tag", device="cuda")
        self.execute, self.accept = inference_adapter(
            spec, settings=self.settings, workspace=self.workspace,
            available=lambda: Memory(2 << 30, 2 << 30),
            upload=lambda ref: self.io.BytesIO(self.data),
            directory=self.root / "archive", hooks=self.hooks,
            event=lambda row: None, schema=V2, resident=self.resident)
        self.archive_dir = self.root / "archive"
        self.target = self.archive_dir / (self.plan.sha256 + ".jsonl")

    def assert_reset(self, aborted_at_least=1):
        snap = self.resident.snapshot()
        self.assertFalse(snap["active"])
        self.assertGreaterEqual(snap["totals"]["aborted"], aborted_at_least)
        self.assertFalse(self.target.exists())
        self.assertEqual([p for p in self.archive_dir.iterdir()
                          if p.suffix == ".partial"], [])

    def test_final_version_mismatch_after_load_aborts_then_retry(self):
        real = self.inf.version_pin
        calls = [0]

        def flaky(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 2:  # the final verify_version, after inference
                raise RuntimeError("injected final version mismatch")
            return real(*args, **kwargs)

        with patch.object(self.inf, "version_pin", side_effect=flaky):
            with self.assertRaises(RuntimeError):
                self.execute(self.plan, lambda done: None, lambda: False)
        self.assertTrue(self.hooks["wd"].called)  # load/inference happened
        self.assert_reset()
        result = self.execute(self.plan, lambda done: None, lambda: False)
        self.assertEqual(self.accept(self.plan, result), result)
        self.assertFalse(self.resident.snapshot()["active"])

    def test_tail_emit_failure_aborts(self):
        from wdv3_server.archive_stream import Writer

        original = Writer.section

        def flaky(self_w, kind, value):
            if kind == "end":
                raise RuntimeError("injected tail failure")
            return original(self_w, kind, value)

        with patch.object(Writer, "section", flaky):
            with self.assertRaises(RuntimeError):
                self.execute(self.plan, lambda done: None, lambda: False)
        self.assertTrue(self.hooks["wd"].called)
        self.assert_reset()

    def test_close_failure_aborts_before_publication(self):
        with patch.object(self.core.Calculator, "close",
                          side_effect=RuntimeError("injected close failure")):
            with self.assertRaises(RuntimeError):
                self.execute(self.plan, lambda done: None, lambda: False)
        self.assertTrue(self.hooks["wd"].called)
        self.assert_reset()

    def test_link_failure_aborts_and_cleans_temp(self):
        with patch("wdv3_server.inference.os.link",
                   side_effect=OSError("injected link failure")):
            with self.assertRaises(OSError):
                self.execute(self.plan, lambda done: None, lambda: False)
        self.assert_reset()
        result = self.execute(self.plan, lambda done: None, lambda: False)
        self.assertEqual(self.accept(self.plan, result), result)

    def test_end_portion_failure_after_publication_keeps_archive(self):
        with patch.object(self.resident, "end_portion",
                          side_effect=RuntimeError("injected capture failure")):
            result = self.execute(self.plan, lambda done: None, lambda: False)
        # Publication was confirmed before capture: archive stands, no
        # retry is possible, and the resident portion was reset.
        self.assertTrue(self.target.is_file())
        self.assertEqual(self.accept(self.plan, result), result)
        self.assertFalse(self.resident.snapshot()["active"])
        self.assertEqual([p.name for p in self.archive_dir.iterdir()],
                         [self.target.name])
        with self.assertRaises(ValueError):  # no re-execution after publish
            self.execute(self.plan, lambda done: None, lambda: False)

    def test_unlink_failure_after_link_keeps_published_archive(self):
        real_unlink = Path.unlink
        triggered = []

        def flaky(self_path, *args, **kwargs):
            if self_path.suffix == ".partial":
                triggered.append(self_path.name)
                raise OSError("injected temp unlink failure")
            return real_unlink(self_path, *args, **kwargs)

        with patch.object(Path, "unlink", flaky):
            result = self.execute(self.plan, lambda done: None, lambda: False)
        self.assertTrue(triggered)  # the injection really fired on temp
        # Link already confirmed publication: cleanup failure cannot
        # unpublish it, and re-execution stays forbidden.
        self.assertTrue(self.target.is_file())
        self.assertEqual(self.accept(self.plan, result), result)
        self.assertFalse(self.resident.snapshot()["active"])
        with self.assertRaises(ValueError):
            self.execute(self.plan, lambda done: None, lambda: False)


if __name__ == "__main__":
    unittest.main()
