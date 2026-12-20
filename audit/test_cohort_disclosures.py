"""Private disclosure journal, exercised via the actual argument parser and file writer."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from . import cohort_search_replay as cli, cohort_registry as registry
from . import danbooru_cohort_scorer as scorer
from . import test_danbooru_cohort_scorer as fixture
from .test_dot_research_pilot import baseline_profile, bounds


class History(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = dict(catalog=str(self.root), split="synthetic")
        self.directory = registry.root(self.base)
        self.directory.mkdir()
        marker = {"store_id": "test"}
        cli.save(self.root / "store.json", marker)
        cli.save(self.directory / "seal", dict(marker=registry.digest(marker), store=str(self.root),
                                                campaign="a"*64))
        data = fixture.Scoring()
        data.setUp()
        for i in range(5):
            data.frame(i, ["x"], "x")
        data.profile("A", [[]]*5)
        data.profile("C", [["x"]]*5)
        report = data.calculate()
        self.scope = scorer.population(data.manifest)
        inputs = (data.manifest, data.labels, fixture.VOCAB, data.run)
        pins = dict(manifest_sha256=scorer.digest(data.manifest), run_sha256=scorer.digest(data.run))
        # Replace only the expensive producer of the pinned inputs, never the release policy.
        self.enterContext(patch.object(cli, "calculate", side_effect=lambda *_: (report.copy(), inputs, pins)))

    def command(self, name, pin=None):
        request = dict(base=self.base)
        if pin:
            request["history_sha256"] = pin
        path = self.root / "request.json"
        path.write_bytes(json.dumps(request).encode())
        init = name == "init"
        args = (["init-history", str(path), "--population", self.scope] if init else
                ["run", str(path), str(self.root), str(self.root / name)])
        with redirect_stdout(StringIO()) as out:
            cli.main([*args, "--sha256", sha256(path.read_bytes()).hexdigest()])
        return out.getvalue().strip()

    def test_publication_then_replay_then_loss(self):
        first = self.command("init")
        self.command("one", first)
        head = cli.read(self.root / "one/operator.json")["next_history_sha256"]
        self.assertEqual(set(cli.read(self.root / "one/agent.json")["profiles"]), {"A", "C"})
        self.assertEqual(scorer.digest(cli.read(self.directory / "disclosures")), head)
        self.assertTrue((self.directory / ("used-" + first)).exists())
        self.command("two", head)
        self.assertEqual(cli.read(self.root / "two/agent.json"), {"suppressed": True})
        with self.assertRaises(ValueError):
            self.command("rollback", first)
        (self.directory / "disclosures").unlink()
        with self.assertRaises(OSError):
            self.command("lost", head)
        self.assertFalse((self.root / "lost/agent.json").exists())
        with self.assertRaises(ValueError):
            self.command("init")
        (self.directory / ("used-" + first)).unlink()
        with self.assertRaises(FileExistsError):
            self.command("init")
        self.assertFalse((self.directory / "disclosures").exists())

    def test_orphan_or_changed_prefix(self):
        orphan = self.directory / "used-orphan"
        orphan.touch()
        with self.assertRaises(ValueError):
            self.command("init")
        orphan.unlink()
        first = self.command("init")
        self.command("one", first)
        head = cli.read(self.root / "one/operator.json")["next_history_sha256"]
        (self.directory / ("used-" + first)).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.command("bad", head)
        self.assertFalse((self.root / "bad").exists())

    def test_inconsistent_store_and_missing_witness(self):
        marker = self.root / "store.json"
        original = marker.read_bytes()
        marker.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.command("init")
        marker.write_bytes(original)
        first = self.command("init")
        (cli.witnesses(self.directory) / "0").unlink()
        with self.assertRaises(ValueError):
            self.command("unverified", first)
        self.assertFalse((self.root / "unverified").exists())


class LocalDefinitions(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WDV3_PRIVATE_CONFIGS"), "operator configs not supplied")
    def test_real_definitions_against_manual_deltas(self):
        from Scripts.tag_utils import restrict_allowed_tags
        root = Path(os.environ["WDV3_PRIVATE_CONFIGS"])
        base = dict(baseline_profile=baseline_profile(), bounds=bounds())
        # Production commitment and production normalizer, without replacing the digest.
        actual = cli.profiles(base, root)
        original = cli.read(root / "candidates.json")
        original["H"] = cli.read(root / "H-local.json")
        for name in ("G-fast", "G", "H"):
            fast = name == "G-fast"
            expected = deepcopy(actual["C" if fast else "E"])
            by_name = {d["name"]: d for d in expected["detectors"]}
            # Independent, fixed positions in the signed lists. Never dump a tag on failure.
            by_name["person"]["rules"]["allowed_tags"] = original[name][6]["value"]
            if not fast:
                by_name["face"]["rules"].update(region_gen_threshold=.35,
                                                 allowed_tags=original[name][9]["value"])
            self.assertTrue(expected == actual[name], "unexpected filter delta")
            for detector in actual[name]["detectors"]:
                if not detector["enabled"]:
                    continue
                index = {"person": 6, "face": 9}[detector["name"]]
                allowed = set(original[name][index]["value"])
                probes = allowed | {"synthetic_unlisted"}
                sample = dict(general=dict.fromkeys(probes, .9), character={})
                filtered = restrict_allowed_tags(sample, SimpleNamespace(**detector["rules"]))
                self.assertTrue(set(filtered["general"]) == allowed, "unexpected regional output")
        self.assertTrue(original["G-fast"][6]["value"] == original["G"][6]["value"])
        self.assertTrue(original["H"][6]["value"] != original["G"][6]["value"])
        self.assertTrue(original["H"][9]["value"] != original["G"][9]["value"])
