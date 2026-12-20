"""V2 reuse_only on a fresh interpreter, with synthetic scores and no rasters.

WDV3_POD_REPLAY_OPERATOR_CONFIGS opts into pinned cohort policies on the
same synthetic resources. Only the three profile JSON files are needed.
"""
import builtins
import hashlib
import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch


@contextmanager
def _without_models(*, worker=False, producer=False):
    # Importing even test_replay to obtain its guard loads inference and replay.
    # Install this stdlib-only guard before the first project import instead.
    trap = Mock(side_effect=AssertionError("model call in clean replay"))
    stubs = {
        "_wdv3_backend.Scripts.region_tagging": SimpleNamespace(RegionTagger=trap),
        "_wdv3_backend.Scripts.model": SimpleNamespace(load_yolo_model=trap),
        "torch": None,
    }
    blocked = {"torch", "ultralytics", "timm", "transformers", *stubs}
    if worker:
        blocked.update(("manager.pod_archive_check", "manager.pod_client", "manager.pod_transport"))
    attempts = []
    original = builtins.__import__

    def forbid(name):
        if name in blocked or name.startswith(prefixes):
            attempts.append(name)
            raise AssertionError(f"forbidden import: {name}")

    prefixes = tuple(name + "." for name in blocked)

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        forbid(name)
        return original(name, globals, locals, fromlist, level)

    class Finder:
        def find_spec(self, fullname, path=None, target=None):
            forbid(fullname)  # Also cover importlib.import_module.

    with ExitStack() as stack:
        stack.enter_context(patch.object(builtins, "__import__", guarded))
        stack.enter_context(patch.object(sys, "meta_path", [Finder(), *sys.meta_path]))
        # Only disposable children may import backend modules that capture a
        # stub by value. Never roll back unrelated imports (notably NumPy).
        if worker or producer:
            for name, stub in stubs.items():
                if name in sys.modules:
                    stack.callback(sys.modules.__setitem__, name, sys.modules[name])
                else:
                    stack.callback(sys.modules.pop, name, None)
                sys.modules[name] = stub
        yield
        trap.assert_not_called()
        if attempts:
            raise AssertionError(f"forbidden imports: {attempts}")


def _prepare(root, targets):
    from wdv3_server import test_replay as fixture
    from wdv3_server.archive_stream import LIMIT, V2, Writer
    from wdv3_server.contract import PROTOCOL, Plan, digest
    from wdv3_server.manifest import LIMITS, schedule
    from audit.test_pod_replay_projection_chain import _entries, _BOXES, _FRAMES

    entries = _entries()
    frames = []
    for i, (entry, sample) in enumerate(zip(entries, _FRAMES, strict=True)):
        person, face = _BOXES[sample["size"]]
        # Two distinct crops on one frame, none on the next.
        boxes = {"person": person}
        if i != 1:
            boxes["face"] = [face, [6, 2, 9, 5]] if i == 0 else face
        frames.append(dict(size=[entry.width, entry.height], bow=sample["bow"],
                           rgb=fixture._sha(f"rgb-{i}"), boxes=boxes))

    def build(profiles):
        plan = Plan(PROTOCOL, "a" * 32, 1, "search", "search", "b" * 64,
                    tuple(e.commitment for e in entries), schedule(entries),
                    digest(profiles), LIMITS, fixture._sha("versions"), fixture.VOCABULARY)
        return fixture.build(plan, entries, profiles, frames)

    header, rows, tail, _ = build((targets[2],))
    archive = root / "archive.v2"
    with archive.open("w", encoding="utf-8", newline="\n") as stream:
        writer = Writer(stream, limit=LIMIT)
        writer.section("header", dict(header, schema=V2))
        for row in rows:
            writer.row(row)
        writer.section("end", tail)
    receipt = dict(schema=V2, archive=tail["end"], size=archive.stat().st_size,
                   sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (root / "spec.json").write_text(json.dumps(header), encoding="utf-8")
    (root / "request.json").write_text(json.dumps(dict(receipt=receipt, targets=targets)),
                                       encoding="utf-8")
    (root / "vocabulary.csv").write_bytes(fixture.LABELS_CSV)
    # Direct stock apply_filters + formatted_text + frame_signature for each
    # target. Keep the oracle in the parent; operator profiles all say "pilot".
    return build(targets)[1], rows


def _worker(root):
    with _without_models(worker=True):
        from audit.test_pod_replay_projection_chain import _load_spec
        from wdv3_server.archive_stream import PodRecords
        from wdv3_server.replay import MissingCrops, dictionary, replay

        spec = _load_spec(root)
        request = json.loads((root / "request.json").read_text("utf-8"))
        receipt, targets = request["receipt"], request["targets"]
        labels = dictionary(root / "vocabulary.csv", spec.plan.vocabulary_sha256)
        check = unittest.TestCase()
        check.assertEqual(spec.profiles, (targets[2],))

        def run(variants):
            source = PodRecords(root / "archive.v2", spec, receipt["sha256"],
                                receipt["size"], lambda n: check.assertLessEqual(n, 768 << 20))
            return replay(source, spec.plan, spec.entries, spec.profiles, labels,
                          targets=variants, receipt=receipt)

        results = list(run(targets))
        for row in results:
            check.assertIs(type(row["model_calls"]), int)
            check.assertEqual(row["model_calls"], 0)

        def miss(padding):
            changed = deepcopy(spec.profiles[0])
            face = next(d for d in changed["detectors"] if d["name"] == "face")
            if padding:
                face["wd_view"]["padding_value"] += 1
            else:
                face["confidence"] = .4 if face["confidence"] != .4 else .5
            # Even the valid prefix must not escape before refusal.
            with check.assertRaises(MissingCrops) as caught:
                run([targets[0], changed])
            plan = caught.exception.plan
            check.assertEqual(plan["schema"], "pod-replay-missing-v1")
            check.assertEqual(plan["model_calls"], 0)
            return plan["entries"]

        report = dict(results=results, geometry=miss(False), crops=miss(True))
        (root / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


class CleanPodReplay(unittest.TestCase):
    def setUp(self):
        self.enterContext(_without_models())
        from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal

        try:
            LowRamMonitor().preflight()
        except LowRamRefusal as error:
            self.skipTest(error.reason)

    def test_synthetic(self):
        from audit.cohort_search_replay import NAMES
        from wdv3_server.test_replay import _profile

        settings = [(False, False, .15), (True, False, .15), (True, True, .15),
                    (True, False, .45), (True, True, .25), (True, True, .85)]
        self._check([_profile(name, *args) for name, args in zip(NAMES, settings, strict=True)])

    @unittest.skipUnless(os.environ.get("WDV3_POD_REPLAY_OPERATOR_CONFIGS"),
                         "operator profile definitions not supplied")
    def test_operator_policies(self):
        from audit import cohort_search_replay as cohort
        from wdv3_server import test_replay as fixture

        configs = Path(os.environ["WDV3_POD_REPLAY_OPERATOR_CONFIGS"])
        variants = cohort.profiles(cohort.read(configs / "base.json"), configs)
        targets = [deepcopy(variants[name]) for name in cohort.NAMES]
        for profile in targets:
            profile["tagger"].update(model="vit", weights_sha256=fixture.WD_WEIGHTS,
                                     labels_sha256=fixture.VOCABULARY)
            for detector in profile["detectors"]:
                detector["model_sha256"] = fixture.DET_WEIGHTS[detector["name"]]
        self._check(targets)

    def _check(self, targets):
        from manager.optimizer_contract import digest, profile_digest, validate_profile
        from wdv3_server.test_replay import _view

        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "WINDIR") if k in os.environ}
        env.update(TEMP=str(root), TMP=str(root), TMPDIR=str(root), HOME=str(root),
                   USERPROFILE=str(root))

        def phase(flag, payload=None):
            command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), flag]
            subprocess.run(command, cwd=root, env=env, input=payload, check=True, timeout=300)

        phase("--prepare", json.dumps(targets, allow_nan=False).encode())
        oracle = root / "oracle.json"
        expected, archived = json.loads(oracle.read_bytes())
        oracle.unlink()
        phase("--worker")
        report = json.loads((root / "report.json").read_text("utf-8"))
        self.assertEqual(len(report["results"]), len(archived) * 6)
        for row, direct in zip(report["results"], expected, strict=True):
            index, target = direct["index"], direct["profile"]
            with self.subTest(frame=index, target=target):
                self.assertEqual((row["index"], row["target"], row["ref"]),
                                 (index, target, direct["identity"]["ref"]))
                self.assertEqual(row["profile_digest"], profile_digest(targets[target]))
                self.assertEqual(row["caption"], direct["caption"])
                self.assertEqual(row["parity"], direct["parity"])
                self.assertEqual(digest(row["result"]), digest(direct["result"]))

        def binding(item):
            return item["index"], item["ref"], item["target"], item["kind"], item["source"]

        self.assertCountEqual([binding(item) for item in report["geometry"]],
                              [(r["index"], r["identity"]["ref"], 1, "yolo_geometry", "face")
                               for r in archived])
        padded = next(d["wd_view"] for d in validate_profile(targets[2])["detectors"]
                      if d["name"] == "face")
        padded["padding_value"] += 1
        owed = []
        existing = {}
        for row in archived:
            key = next(s["computation_key"] for s in row["stages"]
                       if s["stage"] == "yolo_geometry" and s["source"] == "face")
            frame = row["raw"]["frames"][0]
            existing[row["index"]] = sorted({r["view"]["fingerprint"]
                                             for r in frame["detectors"]["face"]})
            for region in frame["detectors"]["face"]:
                view = _view(region["bbox"], frame["image_size"], padded, row["rgb_sha256"])
                owed.append(((row["index"], row["identity"]["ref"], 1, "wd_crop", "face"),
                             region["region_id"], key, view["fingerprint"]))
        self.assertCountEqual([(binding(item), item["region_id"], item["geometry_key"],
                                item["crop_policy"])
                               for item in report["crops"]], owed)
        for item in report["crops"]:
            self.assertEqual(item["existing_fingerprints"], existing[item["index"]])
            self.assertNotIn(item["crop_policy"], item["existing_fingerprints"])


if __name__ == "__main__":
    if sys.argv[1:] in (["--prepare"], ["--worker"]):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        if sys.argv[1] == "--prepare":
            with _without_models(producer=True):
                oracle = _prepare(Path.cwd(), json.load(sys.stdin.buffer))
                Path("oracle.json").write_text(json.dumps(oracle, allow_nan=False), encoding="utf-8")
        else:
            _worker(Path.cwd())
    else:
        unittest.main()
