"""Synthetic registry tests only: temp Manager catalogs, invented pins.

No network, no real databases, no personal data, no images or models.
The fake journal below implements the documented ``head_state()``
interface expected from the ``pod_disclosures`` journal author.
"""
import json
import sqlite3
import tempfile
import threading
import unittest
from hashlib import sha256
from pathlib import Path

from Scripts.low_ram_monitor import LowRamMonitor, LowRamRefusal
from manager.catalog import Catalog
from manager.pod_disclosure_registry import (PodDisclosureRegistry,
                                             RegistryError, composition_pin,
                                             genesis_receipt)
from manager.pod_metrics import digest as registry_digest


def pin(text):
    return sha256(text.encode()).hexdigest()


POP_A, POP_B = pin("population-a"), pin("population-b")
COHORT = pin("cohort-detail-a")
ROOT_A, ROOT_B = "journal-root-a", "journal-root-b"


def frames(prefix="f", groups=(("g0", (0, 1)), ("g1", (2, 3)), ("g2", (4, 5))),
           label="label", size="small", image_start=0):
    return {
        f"{prefix}{i:02d}": dict(
            image_sha256=pin(f"image-{i + image_start}"),
            label_sha256=pin(label), group=group, size=size)
        for group, members in groups for i in members
    }


def cohort_pin(frame_map):
    """pod_disclosures cohort-file pin recomputed independently (docs formula)."""
    hasher = sha256()
    for index, key in enumerate(sorted(frame_map)):
        row = frame_map[key]
        record = dict(group=row["group"], image_sha256=row["image_sha256"],
                      index=index,
                      key_sha256=sha256(key.encode()).hexdigest(),
                      label_sha256=row["label_sha256"], size=row["size"])
        hasher.update(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")).encode() + b"\n")
    return hasher.hexdigest()


def history_pin(cohort, head, seq):
    """Documented journal-attestation formula for adopt_local."""
    return registry_digest({
        "schema": "pod-disclosure-registry-v1",
        "kind": "pod-disclosure-local-history-v1", "cohort_sha256": cohort,
        "local_head": head, "local_seq": seq})


class FakeJournal:
    """Minimal stand-in for the pod_disclosures SQLite journal adapter."""

    def __init__(self, cohort=COHORT):
        self.head = pin("local-genesis")
        self.seq = 0
        self.cohort = cohort
        self.registry_seq = None
        self.registry_head = None

    def head_state(self):
        return dict(local_head=self.head, local_seq=self.seq,
                    cohort_sha256=self.cohort, registry_seq=self.registry_seq,
                    registry_head_sha256=self.registry_head)

    def apply(self, head):
        self.head, self.seq = head, self.seq + 1


class PodDisclosureRegistryTests(unittest.TestCase):
    def catalog(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Catalog(Path(tmp.name) / "data")

    def registry_with_identity(self):
        reg = PodDisclosureRegistry(self.catalog())
        opened = reg.open_identity(frames(), split="search", population=POP_A,
                                   root=ROOT_A,
                                   expected_registry_head=genesis_receipt())
        return reg, opened["identity_id"]

    def bound(self):
        reg, identity = self.registry_with_identity()
        fake = FakeJournal()
        reg.bind_local(identity, cohort_sha256=COHORT, local_head=fake.head,
                       local_seq=0, split="search", population=POP_A, root=ROOT_A,
                       expected_registry_head=reg.head())
        return reg, identity, fake

    def reserve_next(self, reg, identity, fake, after, **over):
        fields = dict(cohort_sha256=COHORT, local_head_before=fake.head,
                      local_head_after=after, local_seq_before=fake.seq,
                      local_seq_after=fake.seq + 1, split="search",
                      population=POP_A, root=ROOT_A,
                      expected_registry_head=reg.head())
        fields.update(over)
        return reg.reserve(identity, **fields)

    # -- composition identity ---------------------------------------------
    def test_composition_pin_ignores_names_labels_and_sizes(self):
        base = composition_pin(frames())
        renamed = composition_pin(frames(
            prefix="frame-", groups=(("x", (0, 1)), ("y", (2, 3)), ("z", (4, 5))),
            label="other-label", size="large"))
        self.assertEqual(base, renamed)
        regrouped = composition_pin(frames(
            groups=(("g0", (0, 1, 2)), ("g1", (3,)), ("g2", (4, 5)))))
        self.assertNotEqual(base, regrouped)
        other = frames()
        other["f00"] = dict(other["f00"], image_sha256=pin("image-other"))
        self.assertNotEqual(base, composition_pin(other))

    def test_identity_stable_across_split_population_root_shifts(self):
        reg, identity = self.registry_with_identity()
        self.assertEqual(reg.head()["seq"], 1)
        shifted = reg.open_identity(
            frames(prefix="renamed-", label="changed"),
            split="search-v2", population=POP_B, root=ROOT_B,
            expected_registry_head=reg.head())
        self.assertEqual(shifted["identity_id"], identity)
        self.assertFalse(shifted["created"])
        self.assertEqual(reg.head()["seq"], 2)  # one alias_observed entry
        for alias in (dict(split="search", population=POP_A, root=ROOT_A),
                      dict(split="search-v2", population=POP_B, root=ROOT_B)):
            self.assertEqual(reg.identity_for(**alias), identity)
        again = reg.open_identity(frames(), split="search", population=POP_A,
                                  root=ROOT_A, expected_registry_head=reg.head())
        self.assertFalse(again["created"])
        self.assertEqual(reg.head()["seq"], 2)  # idempotent, head unmoved
        self.assertEqual((again["status"], again["eligible"]),
                         ("research_only", False))
        self.assertNotIn("selected", json.dumps(again))

    def test_alias_tuple_owned_by_one_identity_only(self):
        reg, identity = self.registry_with_identity()
        different = frames(groups=(("g0", (0, 1, 2)), ("g1", (3,)),
                                   ("g2", (4, 5))))
        with self.assertRaises(RegistryError):
            reg.open_identity(different, split="search", population=POP_A,
                              root=ROOT_A, expected_registry_head=reg.head())
        self.assertEqual(reg.head()["seq"], 1)
        self.assertEqual(reg.identity_for(split="search", population=POP_A,
                                          root=ROOT_A), identity)

    def test_catalog_binding_rejects_paths(self):
        for bad in ("some/path", Path("some/path"), None, 42):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(RegistryError):
                    PodDisclosureRegistry(bad)

    # -- reserve / commit ---------------------------------------------------
    def test_reserve_then_commit_advances_binding_and_head(self):
        reg, identity, fake = self.bound()
        after = pin("local-batch-1")
        reserved = self.reserve_next(reg, identity, fake, after)
        self.assertEqual(reserved["reservation_status"], "pending")
        self.assertEqual(reg.status(identity)["binding"]["local_head"], fake.head)
        # Idempotent retry with the post-reserve receipt changes nothing.
        retry = self.reserve_next(reg, identity, fake, after,
                                  expected_registry_head=reserved["registry_head"])
        self.assertEqual(retry["reservation_id"], reserved["reservation_id"])
        self.assertFalse(retry["created"])
        self.assertEqual(reg.head(), reserved["registry_head"])
        # A stale (pre-reserve) receipt cannot commit: CAS refusal.
        with self.assertRaises(RegistryError):
            reg.commit(reserved["reservation_id"], local_head_after=after,
                       expected_registry_head=genesis_receipt())
        self.assertIsNotNone(reg.status(identity)["pending"])
        fake.apply(after)
        committed = reg.commit(reserved["reservation_id"], local_head_after=after,
                               expected_registry_head=reg.head())
        self.assertEqual(committed["reservation_status"], "committed")
        state = reg.status(identity)
        self.assertEqual(state["binding"], {
            "cohort_sha256": COHORT, "local_head": after, "local_seq": 1,
            "adopted": False})
        self.assertIsNone(state["pending"])
        fake.registry_seq = reg.head()["seq"]
        fake.registry_head = reg.head()["head_sha256"]
        report = reg.reconcile(identity, fake.head_state())
        self.assertEqual(report["reconcile_status"], "consistent")

    def test_commit_requires_exact_planned_head(self):
        reg, identity, fake = self.bound()
        reserved = self.reserve_next(reg, identity, fake, pin("planned"))
        with self.assertRaises(RegistryError):
            reg.commit(reserved["reservation_id"],
                       local_head_after=pin("something-else"),
                       expected_registry_head=reg.head())
        self.assertIsNotNone(reg.status(identity)["pending"])  # unresolved

    def test_concurrent_reserve_exactly_one_wins_cas(self):
        reg, identity, fake = self.bound()
        receipt = reg.head()
        barrier = threading.Barrier(3)
        outcomes, lock = [], threading.Lock()

        def attempt(index):
            barrier.wait()
            try:
                result = self.reserve_next(
                    reg, identity, fake, pin(f"planned-{index}"),
                    expected_registry_head=receipt)
                with lock:
                    outcomes.append(("ok", result["reservation_id"]))
            except RegistryError:
                with lock:
                    outcomes.append(("error", None))

        threads = [threading.Thread(target=attempt, args=(i,)) for i in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(kind for kind, _ in outcomes), ["error", "ok"])

    # -- crash windows --------------------------------------------------------
    def test_crash_after_journal_apply_reconciles_to_commit(self):
        reg, identity, fake = self.bound()
        after = pin("applied-then-crash")
        reserved = self.reserve_next(reg, identity, fake, after)
        bound_receipt = reserved["registry_head"]  # this reservation's receipt
        fake.apply(after)  # journal durable, registry commit never happened
        # Mutation requires the reservation-bound receipt: missing, foreign
        # (even at a smaller seq) and skipped receipts all refuse, no move.
        for bad in (None,
                    {"seq": bound_receipt["seq"], "head_sha256": pin("foreign")},
                    {"seq": max(0, bound_receipt["seq"] - 1),
                     "head_sha256": pin("foreign")},
                    {"seq": bound_receipt["seq"] + 1, "head_sha256": pin("skip")}):
            with self.subTest(bad=bad):
                report = reg.reconcile(identity, fake.head_state(),
                                       expected_registry_head=bad)
                self.assertEqual(report["reconcile_status"],
                                 "blocked_receipt_mismatch")
                self.assertIsNotNone(reg.status(identity)["pending"])
        # Exact cohort is required too: absent cohort never commits.
        state = fake.head_state()
        del state["cohort_sha256"]
        report = reg.reconcile(identity, state,
                               expected_registry_head=bound_receipt)
        self.assertEqual(report["reconcile_status"], "blocked_divergent")
        self.assertIsNotNone(reg.status(identity)["pending"])
        # The journal's own stored receipt must be this reservation's
        # bound receipt: foreign at a smaller seq, or absent, refuses
        # even with the correct external expected receipt.
        for seq, head in ((bound_receipt["seq"] - 1, pin("foreign-journal")),
                          (None, None)):
            with self.subTest(journal_seq=seq):
                fake.registry_seq, fake.registry_head = seq, head
                report = reg.reconcile(identity, fake.head_state(),
                                       expected_registry_head=bound_receipt)
                self.assertEqual(report["reconcile_status"],
                                 "blocked_receipt_mismatch")
                self.assertIsNotNone(reg.status(identity)["pending"])
        fake.registry_seq = bound_receipt["seq"]
        fake.registry_head = bound_receipt["head_sha256"]
        report = reg.reconcile(identity, fake.head_state(),
                               expected_registry_head=bound_receipt)
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        state_after = reg.status(identity)
        self.assertEqual(state_after["binding"]["local_head"], after)
        self.assertIsNone(state_after["pending"])
        again = reg.reconcile(identity, fake.head_state())
        self.assertEqual(again["reconcile_status"], "consistent")

    def test_reconcile_bad_external_with_correct_local_receipt_refuses_then_recovers(self):
        # Production unchanged: the journal-side receipt is correct, the
        # external expected receipt is missing/wrong, so reconcile must
        # neither advance the head nor drop the pending reservation.
        reg, identity, fake = self.bound()
        planned = pin("isolated-reconcile-planned")
        reserved = self.reserve_next(reg, identity, fake, planned)
        bound_receipt = reserved["reservation_receipt"]
        fake.apply(planned)
        fake.registry_seq = bound_receipt["seq"]
        fake.registry_head = bound_receipt["head_sha256"]
        head_before = reg.head()
        for bad in (None,
                    {"seq": bound_receipt["seq"], "head_sha256": pin("foreign")},
                    {"seq": bound_receipt["seq"] + 1, "head_sha256": pin("skip")}):
            with self.subTest(bad=bad):
                report = reg.reconcile(identity, fake.head_state(),
                                       expected_registry_head=bad)
                self.assertEqual(report["reconcile_status"],
                                 "blocked_receipt_mismatch")
                self.assertEqual(reg.head(), head_before)  # unchanged head
                pending = reg.status(identity)["pending"]  # unchanged pending
                self.assertEqual(pending["reservation_id"],
                                 reserved["reservation_id"])
                self.assertEqual(pending["reservation_receipt"], bound_receipt)
        report = reg.reconcile(identity, fake.head_state(),
                               expected_registry_head=bound_receipt)
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        self.assertIsNone(reg.status(identity)["pending"])
        self.assertEqual(reg.status(identity)["binding"]["local_head"], planned)

    def test_crash_before_journal_apply_continues_same_pending_no_release(self):
        reg, identity, fake = self.bound()
        planned = pin("not-yet-applied")
        reserved = self.reserve_next(reg, identity, fake, planned)
        self.assertFalse(hasattr(reg, "release_unapplied"))  # no snapshot drop
        report = reg.reconcile(identity, fake.head_state())
        self.assertEqual(report["reconcile_status"], "pending_unapplied")
        self.assertIsNotNone(reg.status(identity)["pending"])  # not resolved
        with self.assertRaises(RegistryError):  # a different transition blocks
            self.reserve_next(reg, identity, fake, pin("other-transition"))
        # The same transition continues idempotently: identical reserve
        # returns the very same pending reservation (after crash recovery
        # the caller re-reads the current head to obtain its receipt).
        retry = self.reserve_next(reg, identity, fake, planned,
                                  expected_registry_head=reg.head())
        self.assertEqual(retry["reservation_id"], reserved["reservation_id"])
        self.assertFalse(retry["created"])
        fake.apply(planned)  # journal now applies the planned transition
        fake.registry_seq = reserved["reservation_receipt"]["seq"]
        fake.registry_head = reserved["reservation_receipt"]["head_sha256"]
        report = reg.reconcile(identity, fake.head_state(),
                               expected_registry_head=reserved["registry_head"])
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        self.assertEqual(reg.status(identity)["binding"]["local_head"], planned)

    def test_divergent_and_rolled_back_journal_block_without_resolution(self):
        reg, identity, fake = self.bound()
        self.reserve_next(reg, identity, fake, pin("planned"))
        fake.head, fake.seq = pin("divergent"), 1
        report = reg.reconcile(identity, fake.head_state())
        self.assertEqual(report["reconcile_status"], "blocked_divergent")
        self.assertIsNotNone(reg.status(identity)["pending"])
        with self.assertRaises(RegistryError):
            self.reserve_next(reg, identity, fake, pin("another"))

        reg2, identity2, fake2 = self.bound()
        reserved = self.reserve_next(reg2, identity2, fake2, pin("batch-1"))
        fake2.apply(pin("batch-1"))
        reg2.commit(reserved["reservation_id"], local_head_after=fake2.head,
                    expected_registry_head=reg2.head())
        seq_before = reg2.head()["seq"]
        fake2.head, fake2.seq = pin("local-genesis"), 0  # rolled-back journal
        report2 = reg2.reconcile(identity2, fake2.head_state())
        self.assertEqual(report2["reconcile_status"], "blocked_local_divergence")
        self.assertEqual(reg2.head()["seq"], seq_before)  # nothing auto-moved

    def test_reconcile_registry_receipt_ahead_blocks_as_catalog_lag(self):
        reg, identity, fake = self.bound()
        fake.registry_seq = reg.head()["seq"] + 1
        fake.registry_head = pin("lost-catalog-head")
        report = reg.reconcile(identity, fake.head_state())
        self.assertEqual(report["reconcile_status"], "blocked_registry_lag")

    def test_reserve_reply_loss_recovers_bound_receipt_after_advance(self):
        reg, identity_a, fake_a = self.bound()
        planned_a = pin("a-batch-1")
        reserved_a = self.reserve_next(reg, identity_a, fake_a, planned_a)
        original_receipt = reserved_a["reservation_receipt"]
        rid_a = reserved_a["reservation_id"]
        self.assertEqual(original_receipt, reserved_a["registry_head"])
        # Reply lost; an independent campaign B advances the global head.
        opened_b = reg.open_identity(frames(image_start=6), split="other",
                                     population=POP_B, root=ROOT_B,
                                     expected_registry_head=reg.head())
        fake_b = FakeJournal(cohort=pin("cohort-b"))
        reg.bind_local(opened_b["identity_id"], cohort_sha256=fake_b.cohort,
                       local_head=fake_b.head, local_seq=0, split="other",
                       population=POP_B, root=ROOT_B,
                       expected_registry_head=reg.head())
        reserved_b = self.reserve_next(
            reg, opened_b["identity_id"], fake_b, pin("b-batch-1"),
            cohort_sha256=fake_b.cohort, split="other", population=POP_B,
            root=ROOT_B)
        fake_b.apply(pin("b-batch-1"))
        reg.commit(reserved_b["reservation_id"], local_head_after=fake_b.head,
                   expected_registry_head=reg.head())
        self.assertGreater(reg.head()["seq"], original_receipt["seq"])
        # Retry A with the current CAS head: same pending, original bound
        # receipt recovered from the chain, current head reported apart.
        retry = self.reserve_next(reg, identity_a, fake_a, planned_a,
                                  expected_registry_head=reg.head())
        self.assertEqual((retry["reservation_id"], retry["created"]),
                         (rid_a, False))
        self.assertEqual(retry["reservation_receipt"], original_receipt)
        self.assertEqual(retry["registry_head"], reg.head())
        self.assertNotEqual(retry["registry_head"], original_receipt)
        pending = reg.status(identity_a)["pending"]  # recovery via status too
        self.assertEqual(pending["reservation_receipt"], original_receipt)
        # Then the journal applies A and reconcile finishes it.
        fake_a.apply(planned_a)
        fake_a.registry_seq = original_receipt["seq"]
        fake_a.registry_head = original_receipt["head_sha256"]
        report = reg.reconcile(identity_a, fake_a.head_state(),
                               expected_registry_head=original_receipt)
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        self.assertEqual(reg.status(identity_a)["binding"]["local_head"],
                         planned_a)

    # -- old history / adoption ----------------------------------------------
    def test_adopt_local_forbidden_even_with_self_consistent_digest(self):
        # No verified migrator exists: a digest over the caller's own
        # arguments proves nothing, so adoption is forbidden outright.
        reg, identity = self.registry_with_identity()
        cohort = cohort_pin(frames())
        invented_head = pin("invented-local-head")
        with self.assertRaises(RegistryError):  # non-genesis bind refused too
            reg.bind_local(identity, cohort_sha256=cohort,
                           local_head=invented_head, local_seq=3,
                           split="search", population=POP_A, root=ROOT_A,
                           expected_registry_head=reg.head())
        # invented head, seq=3 and a *correct* self-consistent digest of
        # the caller's own arguments must still refuse.
        with self.assertRaises(RegistryError):
            reg.adopt_local(
                identity, frames(), cohort_sha256=cohort,
                local_head=invented_head, local_seq=3,
                local_history_sha256=history_pin(cohort, invented_head, 3),
                split="search", population=POP_A, root=ROOT_A,
                expected_registry_head=reg.head())
        with self.assertRaises(RegistryError):  # any arguments at all
            reg.adopt_local()
        self.assertIsNone(reg.status(identity)["binding"])

    # -- membership ownership -----------------------------------------------------
    def test_partial_overlap_and_regrouping_block_disjoint_allowed(self):
        reg, identity = self.registry_with_identity()
        first = frames()
        overlap = {"o0": first["f00"], "o1": first["f01"]}
        fresh = frames(image_start=6)
        overlap.update({"o2": fresh["f00"], "o3": fresh["f01"]})
        regrouped = frames(groups=(("solo0", (0,)), ("solo1", (1,)),
                                   ("solo2", (2,)), ("solo3", (3,)),
                                   ("solo4", (4,)), ("solo5", (5,))))
        for name, candidate in (("partial [A,B]->[B,C] new alias", overlap),
                                ("same images regrouped", regrouped)):
            with self.subTest(case=name):
                seq_before = reg.head()["seq"]
                with self.assertRaises(RegistryError):
                    reg.open_identity(candidate, split="search-v2",
                                      population=POP_B, root=ROOT_B,
                                      expected_registry_head=reg.head())
                self.assertEqual(reg.head()["seq"], seq_before)  # no fork
        disjoint = reg.open_identity(fresh, split="search-v2", population=POP_B,
                                     root=ROOT_B, expected_registry_head=reg.head())
        self.assertNotEqual(disjoint["identity_id"], identity)
        self.assertTrue(disjoint["created"])

    def test_legacy_identity_without_membership_blocks_until_backfill(self):
        catalog = self.catalog()
        reg = PodDisclosureRegistry(catalog)
        opened = reg.open_identity(frames(), split="search", population=POP_A,
                                   root=ROOT_A,
                                   expected_registry_head=genesis_receipt())
        identity = opened["identity_id"]
        # Simulate a pre-membership registry: drop membership rows and the
        # digest from the creation entry, re-chaining head consistently.
        with catalog.open(True) as db:
            db.execute("DELETE FROM pod_disclosure_registry_membership")
            body = db.execute(
                "SELECT body FROM pod_disclosure_registry_entries WHERE seq=1"
            ).fetchone()[0]
            core = json.loads(body)
            del core["payload"]["membership_sha256"]
            new_head = registry_digest(core)
            text = json.dumps(core, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"))
            db.execute("UPDATE pod_disclosure_registry_entries"
                       " SET body=?,entry_head=? WHERE seq=1", (text, new_head))
            db.execute("UPDATE pod_disclosure_registry_head"
                       " SET head_sha256=? WHERE id=1", (new_head,))
        state = reg.status(identity)
        self.assertEqual(state["membership"],
                         {"images": 0, "verified": False, "legacy": True})
        fake = FakeJournal()
        for call in (
                lambda: reg.open_identity(frames(), split="search",
                                          population=POP_A, root=ROOT_A,
                                          expected_registry_head=reg.head()),
                lambda: reg.open_identity(frames(image_start=6), split="s2",
                                          population=POP_B, root=ROOT_B,
                                          expected_registry_head=reg.head()),
                lambda: reg.bind_local(identity, cohort_sha256=COHORT,
                                       local_head=fake.head, local_seq=0,
                                       split="search", population=POP_A,
                                       root=ROOT_A,
                                       expected_registry_head=reg.head())):
            with self.assertRaises(RegistryError):  # never bypassed by pin/alias
                call()
        report = reg.reconcile(identity, fake.head_state())
        self.assertEqual(report["reconcile_status"],
                         "blocked_membership_unverified")
        with self.assertRaises(RegistryError):  # wrong composition cannot backfill
            reg.backfill_membership(identity, frames(image_start=6),
                                    expected_registry_head=reg.head())
        done = reg.backfill_membership(identity, frames(),
                                       expected_registry_head=reg.head())
        self.assertTrue(done["backfilled"])
        self.assertTrue(reg.status(identity)["membership"]["verified"])
        again = reg.backfill_membership(identity, frames(),
                                        expected_registry_head=reg.head())
        self.assertFalse(again["backfilled"])
        seq_before = reg.head()["seq"]
        disjoint = reg.open_identity(frames(image_start=6), split="s2",
                                     population=POP_B, root=ROOT_B,
                                     expected_registry_head=reg.head())
        self.assertTrue(disjoint["created"])
        self.assertGreater(reg.head()["seq"], seq_before)
        reg.bind_local(identity, cohort_sha256=COHORT, local_head=fake.head,
                       local_seq=0, split="search", population=POP_A, root=ROOT_A,
                       expected_registry_head=reg.head())

    def test_derived_table_deletion_and_tamper_detected(self):
        def pending_setup():
            catalog = self.catalog()
            reg = PodDisclosureRegistry(catalog)
            opened = reg.open_identity(frames(), split="search",
                                       population=POP_A, root=ROOT_A,
                                       expected_registry_head=genesis_receipt())
            identity = opened["identity_id"]
            fake = FakeJournal()
            reg.bind_local(identity, cohort_sha256=COHORT, local_head=fake.head,
                           local_seq=0, split="search", population=POP_A,
                           root=ROOT_A, expected_registry_head=reg.head())
            reserved = self.reserve_next(reg, identity, fake, pin("planned"))
            return catalog, reg, identity, reserved["reservation_id"]

        mutations = [
            ("delete binding",
             "DELETE FROM pod_disclosure_registry_bindings WHERE identity_id=?",
             lambda i, r: (i,)),
            ("tamper binding head",
             "UPDATE pod_disclosure_registry_bindings SET local_head=?"
             " WHERE identity_id=?",
             lambda i, r: (pin("tampered-binding"), i)),
            ("delete pending reservation",
             "DELETE FROM pod_disclosure_registry_reservations"
             " WHERE reservation_id=?",
             lambda i, r: (r,)),
            ("tamper reservation status",
             "UPDATE pod_disclosure_registry_reservations SET status='committed'"
             " WHERE reservation_id=?",
             lambda i, r: (r,)),
            ("delete alias",
             "DELETE FROM pod_disclosure_registry_aliases WHERE split='search'",
             lambda i, r: ()),
            ("tamper alias owner",
             "UPDATE pod_disclosure_registry_aliases SET identity_id=?"
             " WHERE split='search'",
             lambda i, r: (pin("foreign-owner"),)),
            ("delete identity",
             "DELETE FROM pod_disclosure_registry_identities WHERE identity_id=?",
             lambda i, r: (i,)),
            ("delete membership row",
             "DELETE FROM pod_disclosure_registry_membership"
             " WHERE image_sha256=?",
             lambda i, r: (pin("image-0"),)),
            ("re-own membership row",
             "UPDATE pod_disclosure_registry_membership SET identity_id=?"
             " WHERE image_sha256=?",
             lambda i, r: (pin("foreign-owner"), pin("image-0"))),
        ]
        for name, sql, params in mutations:
            with self.subTest(case=name):
                catalog, reg, identity, rid = pending_setup()
                with catalog.open(True) as db:
                    db.execute(sql, params(identity, rid))
                with self.assertRaises(RegistryError):
                    reg.head()
                with self.assertRaises(RegistryError):
                    reg.status(identity)

    # -- catalog loss ----------------------------------------------------------
    def test_lost_catalog_history_blocks_genesis_with_surviving_receipt(self):
        catalog = self.catalog()
        reg = PodDisclosureRegistry(catalog)
        reg.open_identity(frames(), split="search", population=POP_A, root=ROOT_A,
                          expected_registry_head=genesis_receipt())
        surviving = reg.head()
        self.assertGreater(surviving["seq"], 0)
        with catalog.open(True) as db:
            for table in (
                    "pod_disclosure_registry_reservations",
                    "pod_disclosure_registry_bindings",
                    "pod_disclosure_registry_aliases",
                    "pod_disclosure_registry_identities",
                    "pod_disclosure_registry_entries",
                    "pod_disclosure_registry_membership",
                    "pod_disclosure_registry_head"):
                db.execute(f"DROP TABLE {table}")
        rebuilt = PodDisclosureRegistry(catalog)  # empty genesis again
        self.assertEqual(rebuilt.head(), genesis_receipt())
        with self.assertRaises(RegistryError):  # surviving receipt refuses
            rebuilt.open_identity(frames(), split="search", population=POP_A,
                                  root=ROOT_A, expected_registry_head=surviving)

    def test_truncated_entry_chain_is_detected(self):
        catalog = self.catalog()
        reg = PodDisclosureRegistry(catalog)
        opened = reg.open_identity(frames(), split="search", population=POP_A,
                                   root=ROOT_A,
                                   expected_registry_head=genesis_receipt())
        identity = opened["identity_id"]
        with catalog.open(True) as db:
            db.execute("DELETE FROM pod_disclosure_registry_entries"
                       " WHERE seq=(SELECT MAX(seq) FROM"
                       " pod_disclosure_registry_entries)")
        with self.assertRaises(RegistryError):
            reg.head()
        with self.assertRaises(RegistryError):
            reg.status(identity)

    # -- validation / leakage ---------------------------------------------------
    def test_validation_and_no_leakage_in_errors(self):
        reg = PodDisclosureRegistry(self.catalog())
        bad_calls = [
            dict(split="Bad Split", population=POP_A, root=ROOT_A),
            dict(split="search", population="xyz", root=ROOT_A),
            dict(split="search", population=POP_A, root=""),
        ]
        for kwargs in bad_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RegistryError):
                    reg.open_identity(frames(), expected_registry_head=genesis_receipt(),
                                      **kwargs)
        secret = frames(prefix="secretkey-")
        dup = dict(frames())
        dup["zz"] = dict(dup["f00"])
        for bad_frames in ({}, dup):
            with self.assertRaises(RegistryError):
                composition_pin(bad_frames)
        with self.assertRaises(RegistryError) as failure:
            reg.open_identity(secret, split="Bad Split", population=POP_A,
                              root=ROOT_A, expected_registry_head=genesis_receipt())
        for leaked in ("secretkey-", "g0", ROOT_A):
            self.assertNotIn(leaked, str(failure.exception))


class PodDisclosureAuthorizeTests(unittest.TestCase):
    """authorize_db gates on a real temporary Catalog (reserve-gated)."""

    @classmethod
    def setUpClass(cls):
        try:
            LowRamMonitor().preflight()  # the real 768 MiB reserve, once
        except LowRamRefusal as error:
            raise unittest.SkipTest(
                f"768 MiB reserve unavailable on this machine: {error.reason}"
            ) from None

    def bound(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        catalog = Catalog(Path(tmp.name) / "data")
        reg = PodDisclosureRegistry(catalog)
        opened = reg.open_identity(frames(), split="search", population=POP_A,
                                   root=ROOT_A,
                                   expected_registry_head=genesis_receipt())
        identity = opened["identity_id"]
        fake = FakeJournal()
        reg.bind_local(identity, cohort_sha256=COHORT, local_head=fake.head,
                       local_seq=0, split="search", population=POP_A, root=ROOT_A,
                       expected_registry_head=reg.head())
        return catalog, reg, identity, fake

    def reserve_fields(self, reg, fake, after, **over):
        fields = dict(cohort_sha256=COHORT, local_head_before=fake.head,
                      local_head_after=after, local_seq_before=fake.seq,
                      local_seq_after=fake.seq + 1, split="search",
                      population=POP_A, root=ROOT_A,
                      expected_registry_head=reg.head())
        fields.update(over)
        return fields

    def test_reserve_denied_leaves_no_changes(self):
        _, reg, identity, fake = self.bound()
        before = reg.head()
        seen = []

        def deny(db):
            seen.append(db.execute(
                "SELECT seq FROM pod_disclosure_registry_head WHERE id=1"
            ).fetchone()[0])
            return False

        with self.assertRaises(RegistryError):
            reg.reserve(identity, **self.reserve_fields(
                reg, fake, pin("local-batch-1"), authorize_db=deny))
        self.assertEqual(seen, [before["seq"]])  # same transaction, pre-write
        with self.assertRaises(RegistryError):
            reg.reserve(identity, **self.reserve_fields(
                reg, fake, pin("local-batch-1"), authorize_db=lambda db: 1))
        self.assertEqual(before, reg.head())
        self.assertIsNone(reg.status(identity)["pending"])

        def boom(db):
            raise RuntimeError("authorization detail must not leak")

        with self.assertRaises(RegistryError) as failure:
            reg.reserve(identity, **self.reserve_fields(
                reg, fake, pin("local-batch-1"), authorize_db=boom))
        self.assertNotIn("authorization detail", str(failure.exception))
        self.assertEqual(before, reg.head())
        self.assertIsNone(reg.status(identity)["pending"])

    def test_reserve_retry_and_commit_gates(self):
        _, reg, identity, fake = self.bound()
        after = pin("local-batch-1")
        calls = []

        def allow(db):
            calls.append(1)
            return True

        reserved = reg.reserve(identity, **self.reserve_fields(
            reg, fake, after, authorize_db=allow))
        self.assertEqual(reserved["reservation_status"], "pending")
        retry_fields = self.reserve_fields(
            reg, fake, after, authorize_db=lambda db: False)
        with self.assertRaises(RegistryError):
            reg.reserve(identity, **retry_fields)
        self.assertEqual(reg.head(), reserved["registry_head"])
        self.assertEqual(reg.status(identity)["pending"]["reservation_id"],
                         reserved["reservation_id"])

        with self.assertRaises(RegistryError):
            reg.commit(reserved["reservation_id"], local_head_after=after,
                       expected_registry_head=reg.head(),
                       authorize_db=lambda db: False)
        self.assertEqual(reg.head(), reserved["registry_head"])
        state = reg.status(identity)
        self.assertIsNotNone(state["pending"])
        self.assertEqual(state["binding"]["local_seq"], 0)

        committed = reg.commit(reserved["reservation_id"], local_head_after=after,
                               expected_registry_head=reg.head(),
                               authorize_db=allow)
        self.assertEqual(committed["reservation_status"], "committed")
        self.assertEqual(reg.status(identity)["binding"]["local_head"], after)
        self.assertEqual(len(calls), 2)  # reserve + commit, exactly once each

    def test_confirm_bound_exact_receipt_and_refusals(self):
        _catalog, reg, identity, fake = self.bound()
        before = reg.head()
        receipt = reg.confirm_bound(
            identity, cohort_sha256=COHORT, local_head=fake.head, local_seq=0,
            expected_registry_head=before)
        self.assertEqual(receipt, before)  # exact current receipt
        self.assertEqual(reg.head(), before)  # registry not advanced

        def located(db):
            return db.in_transaction  # authorize runs in the same write tx

        self.assertEqual(reg.confirm_bound(
            identity, cohort_sha256=COHORT, local_head=fake.head, local_seq=0,
            expected_registry_head=before, authorize_db=located), before)
        for kwargs in (
                dict(cohort_sha256=pin("other-cohort")),
                dict(local_head=pin("other-head")),
                dict(local_seq=1),
                dict(local_seq=True)):
            with self.subTest(mismatch=kwargs):
                call = dict(cohort_sha256=COHORT, local_head=fake.head,
                            local_seq=0, expected_registry_head=before)
                call.update(kwargs)
                with self.assertRaises(RegistryError):
                    reg.confirm_bound(identity, **call)
                self.assertEqual(reg.head(), before)
        with self.assertRaises(RegistryError):  # stale receipt
            reg.confirm_bound(
                identity, cohort_sha256=COHORT, local_head=fake.head,
                local_seq=0, expected_registry_head=genesis_receipt())
        with self.assertRaises(RegistryError):  # revoked (not exactly True)
            reg.confirm_bound(
                identity, cohort_sha256=COHORT, local_head=fake.head,
                local_seq=0, expected_registry_head=before,
                authorize_db=lambda db: False)
        with self.assertRaises(RegistryError):
            reg.confirm_bound(
                identity, cohort_sha256=COHORT, local_head=fake.head,
                local_seq=0, expected_registry_head=before,
                authorize_db=lambda db: 1)
        self.assertEqual(reg.head(), before)

    def test_confirm_bound_pending_and_unbound_refuse(self):
        _catalog, reg, identity, fake = self.bound()
        after = pin("local-batch-1")
        reserved = reg.reserve(identity, **self.reserve_fields(reg, fake, after))
        with self.assertRaises(RegistryError):  # pending blocks confirmation
            reg.confirm_bound(
                identity, cohort_sha256=COHORT, local_head=fake.head,
                local_seq=0, expected_registry_head=reg.head())
        fake.apply(after)
        reg.commit(reserved["reservation_id"], local_head_after=after,
                   expected_registry_head=reg.head())
        receipt = reg.confirm_bound(
            identity, cohort_sha256=COHORT, local_head=after, local_seq=1,
            expected_registry_head=reg.head())
        self.assertEqual(receipt, reg.head())
        # An identity with no committed binding cannot confirm.
        opened = reg.open_identity(
            frames(image_start=20), split="search", population=POP_B,
            root=ROOT_B, expected_registry_head=reg.head())
        with self.assertRaises(RegistryError):
            reg.confirm_bound(
                opened["identity_id"], cohort_sha256=COHORT,
                local_head=fake.head, local_seq=0,
                expected_registry_head=reg.head())

    def test_confirm_bound_legacy_membership_refuses(self):
        catalog, reg, identity, fake = self.bound()
        with catalog.open(True) as db:  # rewrite to a pre-membership chain
            db.execute("DELETE FROM pod_disclosure_registry_membership")
            entries = {}
            for seq in (1, 2):
                body = db.execute(
                    "SELECT body FROM pod_disclosure_registry_entries WHERE seq=?",
                    (seq,)).fetchone()[0]
                entries[seq] = json.loads(body)
            del entries[1]["payload"]["membership_sha256"]
            head1 = registry_digest(entries[1])
            entries[2]["prev_head"] = head1
            head2 = registry_digest(entries[2])
            for seq, (core, head) in enumerate(
                    ((entries[1], head1), (entries[2], head2)), start=1):
                db.execute(
                    "UPDATE pod_disclosure_registry_entries SET body=?,"
                    "entry_head=? WHERE seq=?",
                    (json.dumps(core, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")), head, seq))
            db.execute("UPDATE pod_disclosure_registry_head"
                       " SET head_sha256=? WHERE id=1", (head2,))
        with self.assertRaises(RegistryError):
            reg.confirm_bound(
                identity, cohort_sha256=COHORT, local_head=fake.head,
                local_seq=0, expected_registry_head=reg.head())

    def test_head_gate_serializes_as_write(self):
        catalog, reg, _identity, _fake = self.bound()
        observed = {}

        def authorize(db):
            observed["in_transaction"] = db.in_transaction
            probe = sqlite3.connect(catalog.file, timeout=0.1)
            try:
                probe.execute("BEGIN IMMEDIATE")
                observed["locked"] = False
                probe.execute("ROLLBACK")
            except sqlite3.OperationalError:
                observed["locked"] = True
            finally:
                probe.close()
            return True

        receipt = reg.head(authorize_db=authorize)
        self.assertEqual(receipt, reg.head())
        self.assertTrue(observed["in_transaction"])
        self.assertTrue(observed["locked"])  # BEGIN IMMEDIATE held during check
        with self.assertRaises(RegistryError):
            reg.head(authorize_db=lambda db: False)

        def boom(db):
            raise RuntimeError("head detail must not leak")

        with self.assertRaises(RegistryError) as failure:
            reg.head(authorize_db=boom)
        self.assertNotIn("head detail", str(failure.exception))


if __name__ == "__main__":
    unittest.main()
