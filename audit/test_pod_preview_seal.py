"""Operator preview approval against a real synthetic preparation seal."""
import json
import secrets
import time
import unittest
from dataclasses import asdict, replace

from audit import test_pod_seal as seal
from audit.remote_package import split_pin
from manager import optimizer_data as data, optimizer_store, pod_preparation as pod
from manager import pod_report_preview as preview
from manager.optimizer_contract import digest, snapshot_digest
from manager.pod_client import Session
from wdv3_server.contract import PROTOCOL, Plan
from wdv3_server.manifest import LIMITS, schedule
from wdv3_server.report_preview import Frame, Region


class EnvironmentProbe:
    def __init__(self, environment):
        self.environment = environment
        self.node = environment.node

    def _exchange(self, method, path, headers, chunks, size, timeout):
        if (method, path) != ("POST", "/v1/environment"):
            raise AssertionError("unexpected transport request")
        return dict(json.loads(chunks[0]), environment=asdict(self.environment))


class PreviewSealTest(unittest.TestCase):
    # Reuse the campaign fixture without inheriting the seal test cases.
    setup_campaign = seal.SealTest.setup_campaign
    import_one = seal.SealTest.import_one

    def test_approval_rechecks_live_grant_and_selects_only_search(self):
        self.setup_campaign(160)
        db, campaign, keys = self.args
        for i in range(len(campaign.requests)):
            self.import_one(i)
        split = pod.seal_split(*self.args, self.isolation, expected_plan_sha256=digest(self.expected))
        baseline = seal.plan()
        baseline["snapshot"] = data.search_snapshot(db, split)
        run = optimizer_store.create_run(db, baseline, split_id=split, versions=seal.versions())
        access = data.AccessContext("queue", split, run["id"])
        args = db, access, campaign, keys
        probe = EnvironmentProbe(self.isolation.search)
        session = Session(PROTOCOL, probe.node, secrets.token_hex(16), 1, secrets.token_hex(16),
                          "search", 10, 1, int(time.time()) + 600)
        live = dict(node_sha256=probe.node, search_environment=pod.LiveSearchEnvironment(session, probe))
        entries = pod.search_entries(*args, **live)
        plan = Plan(PROTOCOL, session.session_id, session.generation, "search", "search",
                    data._split(db, split)["manifest_digest"], tuple(e.commitment for e in entries),
                    schedule(entries), digest("profiles"), LIMITS, digest("versions"),
                    campaign.inventory.vocabulary_sha256)
        grant = seal.grant(plan)
        self.assertEqual(pod.authorize_search(*args, **live, plan=plan, grant=grant), entries)
        pins = dict(split_sha256=split_pin(db, split), search_sha256=snapshot_digest(baseline["snapshot"]),
                    manifest_sha256=digest("scorer"), run_sha256=digest("replay"))
        search = {ref: f for f, ref in data._frames(db, split, "search")}
        closed = data._frames(db, split, "closed")[0][1]
        selected = {entries[-1].ref: (Region(digest("right"), (1, 0, 2, 1)),), entries[0].ref: ()}
        options = dict(**live, **pins, plan=plan, grant=grant, selected=selected)
        approved = preview.approve(*args, **options)
        self.assertEqual(approved.split_id, split)
        self.assertEqual(approved.originals, frozenset(e.image_sha256 for e in entries))
        self.assertEqual(approved.selection.sealed_manifest_sha256, plan.split_sha256)
        self.assertEqual(approved.selection.split_sha256, pins["split_sha256"])
        self.assertEqual(approved.frame_ids, tuple(search[r]["id"] for r in selected))
        self.assertEqual(approved.selection.plan_sha256, plan.sha256)
        self.assertEqual(approved.selection.run_id_sha256, digest(run["id"]))
        self.assertEqual(approved.selection.frames, tuple(
            Frame(r, digest(search[r]["id"]), search[r]["image_sha256"], search[r]["pixel_sha256"],
                  2, 1, regions) for r, regions in selected.items()))

        reordered = replace(plan, inputs=plan.inputs[::-1])
        for name, changes in (
            ("mixed closed", dict(selected={**selected, closed: ()})),
            ("manifest instead of split pin", dict(split_sha256=plan.split_sha256)),
            ("ungranted plan", dict(plan=replace(plan, profiles_sha256=digest("other")))),
            ("granted but reordered", dict(plan=reordered, grant=seal.grant(reordered))),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                preview.approve(*args, **(options | changes))

        # Same node and grant, but the previously approved boot is gone.
        probe.environment = replace(self.isolation.search, boot_id="1" * 32)
        self.assertEqual(probe.environment.node, probe.node)
        with self.assertRaises(ValueError):
            preview.approve(*args, **options)
