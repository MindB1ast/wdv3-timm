import hashlib
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from audit.test_optimizer_data import png
from audit.test_optimizer_store import plan, versions
from manager import optimizer_data as data
from manager.catalog import Catalog
from manager.dot_research_policy import (
    PolicyError,
    ResearchLimits,
    ResearchPolicy,
    SearchPermission,
    validate_policy,
)
from manager.optimizer_api import OptimizerAccess
from manager.optimizer_contract import digest, snapshot_digest
from manager.optimizer_store import OptimizerStore
from Scripts.artifact_store import sha256

NOW = 1_700_000_000.0
VOCAB = b"name,category\nbow,0\nribbon,0\nsafe,9\n"


def sha(content):
    return hashlib.sha256(content).hexdigest()


class Fixture:
    """Real OptimizerAccess with two grants on one sealed search split.

    Each grant gets exactly one real run via OptimizerAccess.create_run,
    mirroring production binding (one run per grant/policy pair).
    """

    def __init__(self, root: Path):
        self.root = root
        self.dataset = root / "dataset"
        self.dataset.mkdir()
        self.labels = root / "labels"
        self.labels.mkdir()
        self.wd = root / "wd"
        self.wd.mkdir()
        (self.wd / "model.safetensors").write_bytes(b"synthetic cache fixture (never loaded)")
        (self.wd / "selected_tags.csv").write_bytes(VOCAB)
        (self.wd / "config.json").write_text(json.dumps({
            "num_classes": 3, "pretrained_cfg": {"input_size": [3, 32, 32],
            "mean": [0.5] * 3, "std": [0.5] * 3, "interpolation": "bilinear"},
        }))
        self.catalog = Catalog(root / "manager")
        self.store = OptimizerStore(self.catalog)
        with self.catalog.open(True) as db:
            db.executemany(
                "INSERT INTO optimizer_verified_pixels(image,pixel) VALUES(?,?)",
                [
                    (image, data.image_identity(png(i))["pixel_sha256"])
                    for i, image in enumerate(sorted(data.REVEALED_PILOT_IMAGE_SHA256))
                ],
            )
        frames = []
        for color in (8, 9, 10, 11):
            name, raw = f"fixture-{color}.png", png(color)
            (self.dataset / name).write_bytes(raw)
            (self.labels / f"fixture-{color}.txt").write_bytes(b"bow" + b" " * color)
            frames.append(dict(id=name, image_sha256=sha(raw), label_status="verified",
                               label_sha256=sha(b"bow" + b" " * color)))
        self.split = data.OptimizerData(self.catalog).seal_split(
            dict(schema_version=1, frames=frames, vocabulary_sha256=sha(VOCAB)),
            load_image=lambda name: (self.dataset / name).read_bytes(),
        )
        with self.catalog.open() as db:
            self.search_digest = snapshot_digest(data.search_snapshot(db, self.split))
        defaults = plan()
        defaults["profile"]["tagger"] = {"model": "vit", "labels_sha256": sha(VOCAB)}
        for detector in defaults["profile"]["detectors"]:
            detector["enabled"] = False
        self.defaults = defaults
        self.baseline = self.store.save_profile(defaults["profile"])
        self.versions = versions()
        self.operator = "o" * 48
        self.tokens = ["a" * 48, "b" * 48]
        grants = {}
        for index in range(2):
            grants[f"grant-{index}"] = dict(
                **{key: defaults[key] for key in ("hypothesis", "bounds", "metric")},
                budget=dict(defaults["budget"], max_seconds=100, max_attempts=3),
                profile_id=self.baseline["id"], split_id=self.split,
                token_sha256=sha(self.tokens[index].encode()), versions=self.versions,
                conditions=dict(tag_definitions="test", dataset_context="synthetic",
                                normalization="canonical"),
                worker=dict(python=sys.executable, dataset_root=str(self.dataset),
                            wd_models={"vit": str(self.wd)},
                            store_path=str(root / f"search-{index}"),
                            attempt_seconds=30, mode="reuse_only"),
                evaluation=dict(store_path=str(root / f"evaluation-{index}"),
                                labels_root=str(self.labels),
                                vocabulary=str(self.wd / "selected_tags.csv")),
            )
        (self.catalog.data / "optimizer-access.json").write_text(json.dumps({
            "schema_version": 1, "operator_token_sha256": sha(self.operator.encode()),
            "grants": grants,
        }))
        self.access = OptimizerAccess(self.catalog)
        self.grants = self.access.grants
        self.runs = [self.access.create_run(f"grant-{i}") for i in range(2)]
        # Pins are taken from the actual created run (validate_plan may
        # normalise bounds/metric), not from the raw grant dict.
        with self.catalog.open() as db:
            from manager.optimizer_store import run as store_run

            record = store_run(db, self.runs[0])
        self.bounds_digest = digest(record["bounds"])
        self.metric_digest = digest(record["metric"])

    def permission(self, permission_id="perm-0", index=0, **kw):
        base = dict(
            permission_id=permission_id,
            grant_name=f"grant-{index}",
            split_id=self.split,
            run_id=self.runs[index],
            snapshot_digest=self.search_digest,
            versions_digest=digest(self.versions),
        )
        base.update(kw)
        return SearchPermission(**base)

    def policy(self, **kw):
        base = dict(
            enabled=True,
            goal="pilot profile research",
            recipient="google-oauth2|114407921700974120301",
            split_id=self.split,
            grant_name="grant-0",
            baseline_profile_id=self.baseline["id"],
            baseline_digest=self.baseline["digest"],
            snapshot_digest=self.search_digest,
            versions=self.versions,
            metric_digest=self.metric_digest,
            bounds_digest=self.bounds_digest,
            methodology_digest="",
            deadline_at=NOW + 1800,
            limits=ResearchLimits.pilot(),
            permissions=(self.permission("perm-0", 0), self.permission("perm-1", 1)),
        )
        base.update(kw)
        return ResearchPolicy(**base)

    def validate(self, policy, access="real"):
        with self.catalog.open() as db:
            return validate_policy(
                policy, db, self.access if access == "real" else access, now=NOW
            )


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.fx = Fixture(Path(self.work.name))

    def assert_reason(self, reason, policy, access="real"):
        with self.assertRaises(PolicyError) as ctx:
            self.fx.validate(policy, access)
        self.assertEqual(ctx.exception.reason, reason)

    def test_valid_policy_binds_to_real_grants_and_runs(self):
        validated = self.fx.validate(self.fx.policy())
        self.assertTrue(validated.enabled)
        self.assertEqual(len(validated.permissions), 2)
        self.assertEqual(validated.limits.workers, 1)

    def test_disabled_and_non_bool_enabled_rejected(self):
        self.assertFalse(ResearchPolicy().enabled)
        self.assert_reason("disabled", replace(self.fx.policy(), enabled=False))
        self.assert_reason("invalid_policy", replace(self.fx.policy(), enabled=1))

    def test_untrusted_grants_source_rejected(self):
        self.assert_reason("untrusted_grants", self.fx.policy(), access=None)

        class NoConfig:
            config = None

        self.assert_reason("untrusted_grants", self.fx.policy(), access=NoConfig())

    def test_invented_run_id_rejected(self):
        policy = self.fx.policy(permissions=(
            self.fx.permission("perm-0", 0),
            self.fx.permission("perm-1", 1, run_id="run-invented-1"),
        ))
        self.assert_reason("run_not_bound", policy)

    def test_busy_run_with_series_rejected(self):
        with self.fx.catalog.open(True) as db:
            db.execute(
                "INSERT INTO optimizer_series(run,request_digest,worker_digest) VALUES(?,?,?)",
                (self.fx.runs[0], "a" * 64, "worker-fixture"),
            )
        self.assert_reason("run_busy", self.fx.policy())

    def test_revoked_policy_rejected(self):
        access = self.fx.access
        original = access.grants["grant-0"]["budget"]
        access.grants["grant-0"]["budget"] = dict(original, max_seconds=999)
        try:
            self.assert_reason("revoked_policy", self.fx.policy())
        finally:
            access.grants["grant-0"]["budget"] = original

    def test_different_pins_rejected(self):
        self.assert_reason(
            "pin_mismatch",
            self.fx.policy(permissions=(
                self.fx.permission("perm-0", 0, versions_digest="0" * 64),
                self.fx.permission("perm-1", 1),
            )),
        )
        self.assert_reason("pin_mismatch", self.fx.policy(snapshot_digest="0" * 64))
        self.assert_reason("pin_mismatch", self.fx.policy(bounds_digest="0" * 64))
        self.assert_reason("pin_mismatch", self.fx.policy(metric_digest="0" * 64))
        self.assert_reason("pin_mismatch", self.fx.policy(methodology_digest="d" * 64))

    def test_repeat_ids_and_grants_rejected(self):
        self.assert_reason(
            "duplicate_id",
            self.fx.policy(permissions=(
                self.fx.permission("p1", 0),
                self.fx.permission("p1", 1),
            )),
        )
        self.assert_reason(
            "duplicate_id",
            self.fx.policy(permissions=(
                self.fx.permission("p1", 0),
                self.fx.permission("p2", 0),
            )),
        )

    def test_closed_or_unknown_data_rejected(self):
        with self.fx.catalog.open() as db:
            with self.assertRaises(PolicyError) as ctx:
                validate_policy(
                    self.fx.policy(split_id="no-such-split"),
                    db, self.fx.access, now=NOW,
                )
            self.assertEqual(ctx.exception.reason, "unknown_split")
        self.assert_reason(
            "pin_mismatch",
            self.fx.policy(permissions=(
                self.fx.permission("perm-0", 0, split_id="other-split"),
                self.fx.permission("perm-1", 1),
            )),
        )

    def test_no_finite_budget_rejected(self):
        cases = [
            replace(self.fx.policy(), limits=None),
            replace(self.fx.policy(), deadline_at=float("inf")),
            replace(self.fx.policy(), deadline_at=NOW - 1),
            replace(self.fx.policy(), deadline_at=NOW + 1800 + 1),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), max_dot_turns=0)),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), max_total_seconds=float("inf"))),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), workers=2)),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), max_model_calls=1)),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), max_dot_turns=99)),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), max_compute_seconds=9999.0)),
            replace(self.fx.policy(), limits=replace(ResearchLimits.pilot(), reserve_mib=64)),
        ]
        for policy in cases:
            with self.assertRaises(PolicyError) as ctx:
                self.fx.validate(policy)
            self.assertEqual(ctx.exception.reason, "invalid_limits", policy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
