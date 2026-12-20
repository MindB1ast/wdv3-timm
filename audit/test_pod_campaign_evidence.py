"""Crash boundaries for one synthetic operator publication; no server or models."""
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from audit import pod_campaign_evidence as campaign
from audit import pod_score_evidence, test_pod_scoring_history as history
from audit.test_pod_archive_to_history import _CompactDeferred
from manager.pod_disclosures import CandidateProfile, PodDisclosureJournal


class CampaignEvidence(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pod_score_evidence.LowRamMonitor, "preflight",
                                       return_value={"available_bytes": 4 << 30}))
        fixture = history.PodScoringHistory()
        self.addCleanup(fixture.doCleanups)
        self.world = w = fixture.make_world()
        self.directory = w.tmp / "publication"
        self.pin = w.tmp / "external.json"
        self.trusted = w.tmp / "external.json.sha256"
        self.ready = self.directory / "ready.json"
        self.sidecar = self.directory / "evidence" / "scores.jsonl"
        self.compact = w.tmp / "compact.jsonl"
        stream = fixture.strict_stream(w.projection)
        with self.compact.open("wb") as out:
            for row in stream:
                out.write(json.dumps(row).encode() + b"\n")
        terminal = stream.expect_terminal()
        receipt = stream.expect_replay_receipt()
        spool = w.tmp / "spool"
        spool.mkdir()
        inputs = fixture._score_kwargs(None, None, str(spool))
        self.context = dict(catalog=fixture.catalog_new, campaign=fixture.campaign, keys=fixture.keys,
                            projection=w.projection, expected_node_sha256=fixture.isolation.search.node,
                            journal_root=w.journal_root, references=inputs["references"],
                            general_vocabulary=inputs["general_vocabulary"])
        self.publication = dict(
            self.context, compact=self.compact, shared={"scope": "synthetic"},
            reader_factory=lambda rows: _CompactDeferred(rows, terminal, receipt),
            registry=w.registry, expected_registry_head=w.registry.head(),
            expected_head_sha256=w.info["head"], grant_name="podgrant", spool_dir=str(spool),
            terminal=dict(inputs["terminal"], end=w.projection.source_plan.sha256))
        self.real_score = campaign.score_and_disclose
        self.score = self.enterContext(patch.object(campaign, "score_and_disclose",
                                                    wraps=self.real_score))

    def publish(self):
        return campaign.publish(self.directory, self.pin, **self.publication)

    def recover(self, expected):
        return campaign.recover(self.directory, self.pin, expected, compact=self.compact, **self.context)

    def reopen(self, expected):
        return campaign.reopen(self.directory, self.pin, expected, **self.context)

    def interrupted(self):
        with self.assertRaises(campaign.PublicationUnknown):
            self.publish()
        self.assertEqual(self.score.call_count, 1)
        self.assertNotEqual(self.world.registry.head(), self.publication["expected_registry_head"])
        self.assertFalse(self.ready.exists())
        self.disclose = self.enterContext(patch.object(PodDisclosureJournal, "disclose",
                                                      side_effect=AssertionError("second disclosure")))
        self.addCleanup(lambda: self.assertEqual(self.disclose.call_count, 0))
        self.addCleanup(lambda: self.assertEqual(self.score.call_count, 1))
        with self.assertRaises(campaign.PublicationUnknown):
            self.publish()

    def before_save(self):
        with patch.object(campaign, "save_evidence", side_effect=OSError("disk full")) as save:
            self.interrupted()
            self.assertEqual(save.call_count, 1)
        self.assertFalse(self.sidecar.exists())
        return json.loads(self.trusted.read_bytes())

    def append_publication(self, pins, code):
        w = self.world
        p = w.projection
        journal = PodDisclosureJournal.open(w.journal_root, split=p.split_id,
                                            population=p.manifest_sha256)
        decision = journal.disclose(
            w.registry, [CandidateProfile(code, campaign.digest(code),
                                          [campaign.digest([code])] * len(p.source_entries))],
            expected_head_sha256=pins.journal_head,
            expected_registry_head=dict(seq=pins.registry_seq, head_sha256=pins.registry_head))
        self.assertEqual(decision["allowed"], [code])
        receipt = decision["registry_receipt"]
        return replace(pins, journal_head=decision["head_after"], registry_seq=receipt["seq"],
                       registry_head=receipt["head_sha256"])

    def interrupted_then_appended(self):
        with patch.object(campaign, "save_evidence", side_effect=OSError("disk full")) as save:
            with self.assertRaises(campaign.PublicationUnknown):
                self.publish()
        original = save.call_args.kwargs["pins"]
        return json.loads(self.trusted.read_bytes()), self.append_publication(original, "E")

    def test_recover_and_reopen_require_independent_current_heads_after_append(self):
        expected, current = self.interrupted_then_appended()
        bad = campaign.digest("substitute")
        for pins in (None, replace(current, journal_head=bad), replace(current, registry_head=bad),
                     replace(current, summary_sha256=bad)):
            self.context["current_pins"] = pins
            with self.assertRaises(campaign.PublicationUnknown):
                self.recover(expected)
            self.assertFalse(self.sidecar.exists())
            self.assertFalse(self.ready.exists())
        self.context["current_pins"] = current
        with self.assertRaises(campaign.PublicationUnknown):
            self.recover(bad)
        result = self.recover(expected)
        self.assertEqual(campaign.digest(result[0]), current.summary_sha256)
        self.assertEqual(self.reopen(expected), result)
        newer = self.append_publication(current, "G")
        for operation in (self.reopen, self.recover):
            with self.assertRaises(campaign.PublicationUnknown):
                operation(expected)
        self.context["current_pins"] = newer
        self.assertEqual(self.reopen(expected), result)
        self.pin.unlink()
        with self.assertRaises(campaign.PublicationUnknown):
            self.reopen(expected)
        self.assertEqual(self.score.call_count, 1)

    def test_current_heads_do_not_authorize_unproven_original_hashes(self):
        _, current = self.interrupted_then_appended()
        summary_path = self.directory / "summary.json"
        original = summary_path.read_bytes()
        external = self.pin.read_bytes()
        for key in ("registry_head", "journal_head"):
            for change_summary in (False, True):
                with self.subTest(key=key, change_summary=change_summary):
                    # Even a separately pinned, internally consistent fixture
                    # must fail if its alleged ancestor is absent at replay.
                    anchor, summary = json.loads(external), json.loads(original)
                    bad = campaign.digest("not in chain")
                    anchor["pins"][key] = bad
                    if change_summary:
                        if key == "registry_head":
                            summary["registry_receipt"]["head_sha256"] = bad
                        else:
                            summary["head_after"] = bad
                    digest = campaign.digest(summary)
                    anchor["pins"]["summary_sha256"] = digest
                    expected = campaign.digest(anchor)
                    self.context["current_pins"] = replace(current, summary_sha256=digest)
                    for path, value in ((summary_path, summary), (self.pin, anchor),
                                        (self.trusted, expected)):
                        path.write_bytes(campaign._canonical(value))
                    with self.assertRaises(campaign.PublicationUnknown):
                        self.recover(expected)
                    self.assertFalse(self.sidecar.exists())
                    self.assertFalse(self.ready.exists())

    def test_marker_failure_prevents_disclosure(self):
        with patch.object(campaign, "_create", side_effect=OSError("disk full")):
            with self.assertRaises(campaign.PublicationUnknown):
                self.publish()
        self.assertEqual(self.score.call_count, 0)
        self.assertEqual(self.world.registry.head(), self.publication["expected_registry_head"])

    def test_lost_score_reply_is_unknown_even_with_committed_registry(self):
        committed = []

        def lose_reply(*args, **kwargs):
            marker = json.loads((self.directory / "attempt.json").read_bytes())
            self.assertEqual(set(marker), {"schema", "projection_sha256", "attempt_id"})
            self.assertEqual(marker, json.loads((self.world.tmp / "external.json.attempt").read_bytes()))
            summary = self.real_score(*args, **kwargs)
            committed.append(summary["registry_receipt"])
            raise OSError("lost reply")

        self.score.side_effect = lose_reply
        self.interrupted()
        self.assertEqual(len(committed), 1)
        self.assertEqual(committed[0], self.world.registry.head())
        self.assertFalse((self.directory / "summary.json").exists())
        self.assertFalse(self.pin.exists())
        with self.assertRaises(campaign.PublicationUnknown):
            self.recover("0" * 64)
        with self.assertRaises(campaign.PublicationUnknown):
            campaign.publish(self.world.tmp / "another", self.pin, **self.publication)

    def test_summary_without_independent_digest_is_not_a_trust_root(self):
        create = campaign._create

        def fail_digest(path, value):
            if path == self.trusted:
                raise OSError("external store offline")
            create(path, value)

        with patch.object(campaign, "_create", side_effect=fail_digest):
            self.interrupted()
        self.assertTrue((self.directory / "summary.json").is_file())
        self.assertFalse(self.trusted.exists())
        reconstructed = campaign.digest(json.loads(self.pin.read_bytes()))
        with self.assertRaises(campaign.PublicationUnknown):
            self.recover(reconstructed)
        self.assertFalse(self.sidecar.exists())

    def test_summary_write_failure_does_not_issue_pin_or_retry(self):
        create = campaign._create

        def fail_summary(path, value):
            if path.name == "summary.json":
                raise OSError("disk full")
            create(path, value)

        with patch.object(campaign, "_create", side_effect=fail_summary):
            self.interrupted()
        self.assertFalse(self.pin.exists())
        self.assertFalse(self.trusted.exists())
        self.assertFalse(self.sidecar.exists())

    def test_recovery_requires_current_search_access(self):
        expected = self.before_save()
        (self.context["catalog"].data / "optimizer-access.json").unlink()
        with patch.object(campaign, "save_evidence") as save:
            with self.assertRaises(campaign.PublicationUnknown):
                self.recover(expected)
            self.assertEqual(save.call_count, 0)
        self.assertFalse(self.ready.exists())

    def test_rebuild_from_pinned_compact_only_then_reopen_without_compact(self):
        expected = self.before_save()
        head = self.world.registry.head()
        with self.assertRaises(campaign.PublicationUnknown):
            self.reopen(expected)
        with self.assertRaises(campaign.PublicationUnknown):
            self.recover("0" * 64)
        for path in (self.pin, self.directory / "summary.json", self.directory / "headers.json",
                     self.directory / "shared.json", self.compact):
            with self.subTest(path=path.name):
                saved = path.read_bytes()
                try:
                    if path == self.pin:
                        path.unlink()
                    elif path == self.compact:
                        path.write_bytes(b" " + saved)  # same JSON, different measured bytes
                    else:
                        path.write_bytes(b"{}")
                    with self.assertRaises(campaign.PublicationUnknown):
                        self.recover(expected)
                    self.assertFalse(self.sidecar.exists())
                    self.assertFalse(self.ready.exists())
                finally:
                    path.write_bytes(saved)
        with patch.object(campaign, "_measure_import", side_effect=AssertionError("remeasured")):
            result = self.recover(expected)
        self.assertEqual(result[0], json.loads((self.directory / "summary.json").read_bytes()))
        self.assertEqual(result[0]["registry_receipt"], head)
        self.assertEqual(set(result[2]), {"A", "C"})
        self.compact.unlink()
        self.assertEqual(self.reopen(expected), result)
        self.assertEqual(self.world.registry.head(), head)

    def test_linked_but_uncommitted_evidence_must_be_verified_not_replaced(self):
        with patch.object(campaign, "_ready", side_effect=OSError("interrupted")):
            self.interrupted()
        expected = json.loads(self.trusted.read_bytes())
        saved = self.sidecar.read_bytes()
        with self.assertRaises(campaign.PublicationUnknown):
            self.reopen(expected)
        with patch.object(campaign, "save_evidence") as save:
            self.sidecar.write_bytes(saved[:-1])
            with self.assertRaises(campaign.PublicationUnknown):
                self.recover(expected)
            self.assertFalse(self.ready.exists())
            self.sidecar.write_bytes(saved)
            result = self.recover(expected)
            self.assertEqual(self.reopen(expected), result)
            self.assertEqual(save.call_count, 0)

    def test_losing_external_pin_invalidates_even_completed_publication(self):
        summary, expected = self.publish()
        self.assertEqual(campaign.digest(self.reopen(expected)[0]), campaign.digest(summary))
        self.pin.unlink()
        for operation in (self.reopen, self.recover):
            with self.assertRaises(campaign.PublicationUnknown):
                operation(expected)
        self.assertEqual(self.score.call_count, 1)
