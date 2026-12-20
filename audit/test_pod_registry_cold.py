"""Cold operator restore against temporary synthetic Manager catalogs."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from audit import pod_campaign_evidence as campaign, pod_score_evidence as evidence
from audit.test_pod_disclosure_registry import POP_A, POP_B, ROOT_A, ROOT_B, frames
from manager.catalog import Catalog
from manager.pod_disclosure_registry import PodDisclosureRegistry, RegistryError, genesis_receipt
from manager.pod_metrics import digest


class ColdRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalog = Catalog(self.tmp / "data")
        self.memory = self.enterContext(patch.object(evidence.LowRamMonitor, "preflight"))
        self.memory.return_value = {"available_bytes": 4 << 30}

    def cold(self):
        return PodDisclosureRegistry(self.catalog, before_verify=evidence.admit_registry_open)

    def populate(self):
        registry = PodDisclosureRegistry(self.catalog)
        registry.open_identity(frames(), split="search", population=POP_A, root=ROOT_A,
                               expected_registry_head=genesis_receipt())
        return registry

    def budget(self, head):
        pins = evidence.OperatorPins(digest({}), digest("journal"), head["seq"], head["head_sha256"])
        with self.catalog.open() as db:
            db.execute("BEGIN")
            return (768 << 20) + evidence._registry_bytes(db, pins)

    def test_current_head_and_exact_boundary_in_one_transaction(self):
        registry = self.populate()
        first = self.budget(registry.head())
        registry.open_identity(frames(image_start=100), split="search", population=POP_B,
                               root=ROOT_B, expected_registry_head=registry.head())
        latest = registry.head()
        threshold = self.budget(latest)
        self.assertGreater(threshold, first)
        with patch.object(PodDisclosureRegistry, "_verified_inner") as verify:
            for available in (first, threshold - 1, None, True):
                self.memory.return_value = {"available_bytes": available}
                with self.assertRaises(evidence.EvidenceError):
                    self.cold()
            verify.assert_not_called()

        self.memory.return_value = {"available_bytes": threshold}
        original = PodDisclosureRegistry._verified_inner
        with patch.object(evidence, "_registry_work", wraps=evidence._registry_work) as estimate:
            def replay(instance, db, row):
                self.assertIs(db, estimate.call_args.args[0])
                self.assertTrue(db.in_transaction)
                self.assertEqual(db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH), 1 << 20)
                result = original(instance, db, row)
                self.assertEqual(result, latest)
                return result

            with patch.object(PodDisclosureRegistry, "_verified_inner", autospec=True,
                              side_effect=replay) as verify:
                self.cold()
                verify.assert_called_once()

    def test_empty_and_tampered_genesis(self):
        self.cold()
        self.assertEqual(self.cold().head(), genesis_receipt())
        with self.catalog.open(True) as db:
            db.execute("UPDATE pod_disclosure_registry_head SET head_sha256=?", (digest("bad"),))
        with self.assertRaises(RegistryError):
            self.cold()

    def test_chain_and_derived_state_still_verified(self):
        self.populate()
        with self.catalog.open(True) as db:
            db.execute("UPDATE pod_disclosure_registry_identities SET frames=frames+1")
        with self.assertRaises(RegistryError):
            self.cold()
        with self.catalog.open(True) as db:
            db.execute("UPDATE pod_disclosure_registry_identities SET frames=frames-1")
            db.execute("UPDATE pod_disclosure_registry_entries SET body='{}' WHERE seq=1")
        with self.assertRaises(RegistryError):
            self.cold()

    def test_sql_rejection_before_replay(self):
        self.populate()
        with patch.object(PodDisclosureRegistry, "_verified_inner") as verify:
            for size in (65537, 2 << 20):
                with self.catalog.open(True) as db:
                    db.execute("UPDATE pod_disclosure_registry_entries SET body=zeroblob(?) "
                               "WHERE seq=1", (size,))
                with self.assertRaises((evidence.EvidenceError, sqlite3.Error)):
                    self.cold()
            verify.assert_not_called()

    def test_reopen_refuses_before_replay_when_memory_unknown(self):
        head = self.populate().head()
        attempt = {"projection_sha256": digest("projection")}
        summary = dict(head_after=digest("journal"), registry_receipt=head)
        anchor = dict(schema="operator-campaign-pin-v2", attempt_sha256=digest(attempt),
                      shared_sha256=digest({}), pins=dict(
                          summary_sha256=digest(summary), journal_head=summary["head_after"],
                          registry_seq=head["seq"], registry_head=head["head_sha256"]))
        expected = digest(anchor)
        directory = self.tmp / "publication"
        directory.mkdir()
        (directory / "ready.json").touch()
        self.memory.return_value = {"available_bytes": None}
        with patch.object(campaign, "_load", side_effect=[
                expected, anchor, attempt, attempt, {"anchor_sha256": expected}, summary, {}]), \
                patch.object(PodDisclosureRegistry, "_verified_inner") as verify:
            with self.assertRaises(campaign.PublicationUnknown):
                campaign.reopen(directory, self.tmp / "pin", expected, catalog=self.catalog,
                                projection=SimpleNamespace(**attempt), journal_root=None,
                                campaign=None, keys=None, expected_node_sha256=None,
                                references=None, general_vocabulary=None)
            self.memory.assert_called_once()
            verify.assert_not_called()
