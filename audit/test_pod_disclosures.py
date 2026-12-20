"""Synthetic journal + registry integration tests only.

Temp directories, invented digests, a real temporary ``manager.catalog.Catalog``
for the registry side. No network, no real data, no images or models, no
active publications: every result stays ``research_only`` and nothing is
ever handed to an agent.
"""
import contextlib
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import manager.pod_disclosures as pod_disclosures
from audit.danbooru_cohort_scorer import CALLS, digest as old_digest
from audit.danbooru_cohort_scorer import initial_history, population, project
from manager.catalog import Catalog
from manager.pod_disclosure_registry import (PodDisclosureRegistry, RegistryError,
                                             composition_pin, genesis_receipt)
from manager.pod_disclosures import (SCHEMA, CandidateProfile, DisclosureError,
                                     DisclosureUncertain,
                                     PodDisclosureJournal, population_for)
from manager.pod_metrics import ExpectedFrame, digest


def pin(text):
    return sha256(text.encode()).hexdigest()


POP = pin("split-population")
VA, VB, VC, VD, VE = (pin(f"value-{c}") for c in "abcde")


def frames(count=11, prefix="f"):
    return {f"{prefix}{i:02d}": dict(image_sha256=pin(f"img-{prefix}-{i}"),
                                     label_sha256=pin("x"),
                                     group=f"g{i}", size="small")
            for i in range(count)}


def cand(code, values):
    return CandidateProfile(code, pin(code), values)


def values_bytes(values):
    return b"".join((value + "\n").encode("ascii") for value in values)


VOCAB = b"name,category\nx,0\ny,0\nz,0\n"


@contextlib.contextmanager
def raw_db(db):
    """A closed-after-use raw connection (Windows keeps open files locked)."""
    raw = sqlite3.connect(db)
    try:
        yield raw
        raw.commit()
    finally:
        raw.close()


def raw_db_rows(db, seq):
    """The record text at a row, or None when the row is absent."""
    with raw_db(db) as raw:
        row = raw.execute("SELECT record FROM records WHERE seq=?",
                          (seq,)).fetchone()
    return None if row is None else row[0]


class PodDisclosures(unittest.TestCase):
    def catalog(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Catalog(Path(tmp.name) / "data")

    def journal(self, count=11, split="search", population=POP, reg=None,
                root=None, prefix="f"):
        if reg is None:
            reg = PodDisclosureRegistry(self.catalog())
        if root is None:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name) / "root"
        info = PodDisclosureJournal.initialize(
            root, split=split, population=population,
            frames=frames(count, prefix=prefix),
            registry=reg, expected_registry_head=reg.head())
        return root, reg, info

    def open_journal(self, root, split="search", population=POP):
        return PodDisclosureJournal.open(root, split=split, population=population)

    def call(self, journal, reg, head, candidates, receipt=None, authorize_db=None):
        return journal.disclose(reg, candidates, expected_head_sha256=head,
                                expected_registry_head=receipt or reg.head(),
                                authorize_db=authorize_db)

    def state(self, root, split="search", population=POP):
        return self.open_journal(root, split, population).head_state()

    # -- genesis, binding, head_state ----------------------------------------
    def test_initialize_binding_idempotent_and_operator_info(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        self.assertEqual(identity, composition_pin(frames()))
        self.assertEqual((info["status"], info["eligible"], info["audience"]),
                         ("research_only", False, "operator"))
        self.assertEqual((info["frames"], info["groups"]), (11, 11))
        status = reg.status(identity)
        self.assertEqual(status["binding"], {
            "cohort_sha256": info["cohort_sha256"], "local_head": info["head"],
            "local_seq": 0, "adopted": False})
        self.assertTrue(status["membership"]["verified"])
        self.assertIsNone(status["pending"])
        state = self.state(root)
        self.assertEqual(state, {
            "local_head": info["head"], "local_seq": 0,
            "cohort_sha256": info["cohort_sha256"],
            "registry_seq": info["registry_seq"],
            "registry_head_sha256": info["registry_head_sha256"]})
        before = reg.head()
        again = PodDisclosureJournal.initialize(
            root, split="search", population=POP, frames=frames(), registry=reg,
            expected_registry_head=reg.head())
        self.assertEqual(again["head"], info["head"])
        self.assertFalse(again["bound"])
        self.assertEqual(reg.head(), before)  # idempotent, head unmoved
        self.assertEqual(self.state(root), state)

    # -- batches, suppression, operator-only decisions -----------------------
    def test_batches_pairwise_joint_and_operator_only_decision(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        head = info["head"]
        first = self.call(journal, reg, head, {"A": cand("A", [VA] * 11)})
        self.assertEqual(first["allowed"], ["A"])
        self.assertEqual(first["batch_index"], 0)
        self.assertNotEqual(first["head_after"], first["head_before"])
        self.assertEqual(reg.status(identity)["binding"]["local_head"],
                         first["head_after"])
        self.assertEqual(first["registry_receipt"], reg.head())  # exact commit receipt
        self.assertEqual(first["registry_receipt"],
                         reg.status(identity)["registry_head"])
        head = first["head_after"]
        second = self.call(journal, reg, head, [cand("C", [VB] * 6 + [VA] * 5)])
        self.assertEqual(second["allowed"], ["C"])
        head = second["head_after"]
        # Joint pattern (A,B,C) isolates frame 5 alone -> suppressed, no append,
        # no reserve: the registry binding and head stay where they were.
        third = self.call(journal, reg, head, [cand("E", [VA] * 5 + [VC] * 6)])
        self.assertTrue(third["suppressed"])
        self.assertEqual((third["allowed"], third["batch_index"]), ([], None))
        self.assertEqual(third["head_after"], head)
        self.assertEqual(self.state(root)["local_seq"], 2)
        self.assertIsNone(reg.status(identity)["pending"])
        fourth = self.call(journal, reg, head, [cand("G-fast", [VD] * 11)])
        self.assertEqual((fourth["allowed"], fourth["batch_index"]),
                         (["G-fast"], 2))
        for decision in (first, second, third, fourth):
            self.assertEqual(decision["status"], "research_only")
            self.assertFalse(decision["eligible"])
            text = json.dumps(decision)
            for secret in ("selected", VA, VB, '"f00"', '"g0"'):
                self.assertNotIn(secret, text)

    def test_suppression_touches_neither_journal_nor_registry(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        head, receipt = info["head"], reg.head()
        few = self.call(journal, reg, head, [cand("E", [VE] * 4 + [VA] * 7)])
        self.assertTrue(few["suppressed"])  # differs from A in only 4 groups
        self.assertEqual(few["registry_receipt"], receipt)  # confirmed unchanged
        self.assertEqual(reg.head(), receipt)
        self.assertIsNone(reg.status(info["identity_id"])["pending"])
        self.assertEqual(self.state(root)["local_seq"], 0)
        unique = [pin(f"unique-{i}") for i in range(11)]
        denied = self.call(journal, reg, head, [cand("A", unique)])
        self.assertTrue(denied["suppressed"])  # each genesis pattern in 1 group
        self.assertEqual(reg.head(), receipt)

    def test_groups_below_minimum_suppressed(self):
        root, reg, info = self.journal(count=3)
        decision = self.call(self.open_journal(root), reg, info["head"],
                             [cand("A", [VA] * 3)])
        self.assertTrue(decision["suppressed"])
        self.assertEqual(decision["groups"], 3)
        self.assertEqual(reg.head()["seq"], info["registry_seq"])

    # -- two writers on one head ---------------------------------------------
    def test_two_writers_same_head_exactly_one_publishes(self):
        # A is published first; then C and E race from the same head. Each
        # differs from A pairwise in 6 of the 11 groups but they share
        # frame 5: the joint pattern (A,C,E) lives in one group, so at
        # most one of the two can ever be published.
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        head = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])["head_after"]
        receipt = reg.head()
        candidates = {"C": cand("C", [VB] * 6 + [VA] * 5),
                      "E": cand("E", [VA] * 5 + [VC] * 6)}
        barrier = threading.Barrier(2)
        outcomes, lock = [], threading.Lock()

        def writer(candidate):
            barrier.wait()
            try:
                decision = self.call(journal, reg, head, [candidate], receipt=receipt)
                with lock:
                    outcomes.append(("ok", decision))
            except DisclosureError:
                with lock:
                    outcomes.append(("error", None))

        threads = [threading.Thread(target=writer, args=(candidate,))
                   for candidate in (candidates["C"], candidates["E"])]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(kind for kind, _ in outcomes), ["error", "ok"])
        ok = next(decision for kind, decision in outcomes if kind == "ok")
        winner = ok["allowed"][0]
        loser = "E" if winner == "C" else "C"
        # A plus exactly one race winner.
        self.assertEqual(self.state(root)["local_seq"], 2)
        head = ok["head_after"]
        self.assertEqual(reg.status(info["identity_id"])["binding"]["local_head"],
                         head)
        # The loser was not published; retrying it from the new head is
        # suppressed by support (joint pattern in one group), not published.
        again = self.call(journal, reg, head, [candidates[loser]])
        self.assertTrue(again["suppressed"])
        self.assertEqual(again["previously_released"], [])
        confirmed = self.call(journal, reg, head, [candidates[winner]])
        self.assertEqual(confirmed["previously_released"], [winner])
        self.assertEqual(self.state(root)["local_seq"], 2)

    # -- previously released identity and conflicts ---------------------------
    def test_previously_released_identity_and_conflicts(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        head = self.call(journal, reg, info["head"], {
            "A": cand("A", [VA] * 11),
            "C": cand("C", [VB] * 6 + [VA] * 5)})["head_after"]
        again = self.call(journal, reg, head,
                          [cand("A", [VA] * 11), cand("E", [VC] * 11)])
        self.assertEqual(again["previously_released"], ["A"])
        self.assertEqual(again["allowed"], ["E"])
        head = again["head_after"]
        only = self.call(journal, reg, head, [cand("A", [VA] * 11)])
        self.assertTrue(only["suppressed"])
        self.assertEqual(only["head_after"], head)
        for bad in (cand("A", [VD] * 11),  # same code+pin, different values
                    CandidateProfile("A", pin("other"), [VA] * 11)):
            with self.subTest(bad=bad.code):
                with self.assertRaises(DisclosureError):
                    self.call(journal, reg, head, [bad])
        still = self.call(journal, reg, head, [cand("A", [VA] * 11)])
        self.assertTrue(still["suppressed"])  # failures appended nothing
        self.assertEqual(self.state(root)["local_seq"], 2)

    # -- candidate validation ---------------------------------------------------
    def test_candidate_validation_and_one_shot_generator(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        head = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])["head_after"]
        for values in ([VA] * 10, [VA] * 12, [VA] * 10 + ["not-a-pin"]):
            with self.subTest(length=len(values)):
                with self.assertRaises(DisclosureError):
                    self.call(journal, reg, head, [cand("C", values)])
        with self.assertRaises(DisclosureError):
            CandidateProfile("Z", pin("Z"), [VA] * 11)
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("C", [VB] * 11), cand("C", [VB] * 11)])

        def boom():
            yield VA
            raise RuntimeError("boom-marker")

        with self.assertRaises(DisclosureError) as failure:
            self.call(journal, reg, head, [cand("C", boom())])
        self.assertNotIn("boom-marker", str(failure.exception))
        decision = self.call(journal, reg, head, {"C": dict(
            profile_sha256=pin("C"), values=(v for v in [VB] * 6 + [VA] * 5))})
        self.assertEqual(decision["allowed"], ["C"])

    # -- argument validation before any mutation ------------------------------
    def test_argument_validation_before_any_mutation(self):
        reg = PodDisclosureRegistry(self.catalog())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "root"
        for kwargs in (dict(split="Bad Split", population=POP, frames=frames()),
                       dict(split="search", population="xyz", frames=frames()),
                       dict(split="search", population=POP, frames={})):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                with self.assertRaises(DisclosureError):
                    PodDisclosureJournal.initialize(
                        root, registry=reg, expected_registry_head=reg.head(),
                        **kwargs)
        with self.assertRaises(DisclosureError):  # not the trusted registry
            PodDisclosureJournal.initialize(
                root, split="search", population=POP, frames=frames(),
                registry=object(), expected_registry_head=reg.head())
        self.assertFalse(root.exists())  # validation precedes creation
        self.assertEqual(reg.head(), genesis_receipt())
        root2, reg2, info = self.journal()
        journal = self.open_journal(root2)
        head = info["head"]
        for head_bad, receipt_bad in ((None, reg2.head()), (pin("stale"), reg2.head()),
                                      (head, {"seq": 1}),
                                      (head, {"seq": -1, "head_sha256": pin("x")})):
            with self.subTest(head=bool(head_bad is None), receipt=repr(receipt_bad)):
                with self.assertRaises(DisclosureError):
                    self.call(journal, reg2, head_bad,
                              [cand("A", [VA] * 11)], receipt=receipt_bad)
        self.assertEqual(self.state(root2)["local_seq"], 0)
        shuffled = [ExpectedFrame(k, v["image_sha256"], v["label_sha256"],
                                  v["group"], v["size"])
                    for k, v in reversed(list(frames().items()))]
        info2 = PodDisclosureJournal.initialize(
            root2.parent / "root2b", split="search", population=POP,
            frames=shuffled, registry=reg2, expected_registry_head=reg2.head())
        decision = self.call(self.open_journal(root2.parent / "root2b"), reg2,
                             info2["head"], [cand("A", [VA] * 11)])
        self.assertEqual(decision["allowed"], ["A"])  # canonical sorted order

    # -- historical values files are re-hashed before use ---------------------
    def test_historical_values_files_hashed_before_use(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        head = decision["head_after"]
        profiles = root / f"search-{POP}" / "profiles"
        name = f"A-{pin('A')}-{sha256(values_bytes([VA] * 11)).hexdigest()}.jsonl"
        target = profiles / name
        self.assertTrue(target.is_file())
        target.write_bytes(values_bytes([VD] * 11))  # substituted old A
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("C", [VB] * 11)])
        target.write_bytes(values_bytes([VA] * 11))
        restored = self.call(journal, reg, head, [cand("C", [VB] * 11)])
        self.assertEqual(restored["allowed"], ["C"])
        head = restored["head_after"]
        target.unlink()  # lost released file
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("E", [VC] * 11)])
        target.write_bytes(values_bytes([VA] * 11))
        cohort = root / f"search-{POP}" / "cohort.jsonl"
        cohort.unlink()
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("E", [VC] * 11)])
        cohort.write_bytes(b"group,image_sha256\n")  # present but wrong bytes
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("E", [VC] * 11)])
        cohort.unlink()
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("E", [VC] * 11)])

    def test_journal_database_tamper_and_loss_never_bypass(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        head = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])["head_after"]
        db = root / f"search-{POP}" / "journal.db"
        with raw_db(db) as raw:
            text = raw.execute("SELECT record FROM records WHERE seq=1").fetchone()[0]
            raw.execute("UPDATE records SET record=? WHERE seq=1",
                        (text.replace(pin("A"), pin("tampered")),))
        with self.assertRaises(DisclosureError):  # chain digest mismatch
            self.call(journal, reg, head, [cand("C", [VB] * 11)])
        with raw_db(db) as raw:
            raw.execute("DELETE FROM reservations WHERE seq=1")
        with self.assertRaises(DisclosureError):  # reservation row missing
            self.call(journal, reg, head, [cand("C", [VB] * 11)])
        with self.assertRaises(DisclosureError):
            self.state(root)
        with raw_db(db) as raw:
            raw.execute("DELETE FROM records WHERE seq=1")
        with self.assertRaises(DisclosureError):  # batch record gone, row left
            self.call(journal, reg, info["head"], [cand("C", [VB] * 11)])
        for bad_head in (None, pin("stale"), info["head"]):  # stale/rollback
            with self.subTest(bad_head=bad_head):
                with self.assertRaises(DisclosureError):
                    self.call(journal, reg, bad_head, [cand("C", [VB] * 11)])
        with self.assertRaises(DisclosureError):  # foreign population
            self.call(self.open_journal(root, population=pin("other")), reg,
                      head, [cand("C", [VB] * 11)])
        db.unlink()  # lost journal
        with self.assertRaises(DisclosureError):
            self.state(root)
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, head, [cand("C", [VB] * 11)])
        with self.assertRaises(DisclosureError):  # and no implicit re-genesis
            PodDisclosureJournal.initialize(root, split="search", population=POP,
                                            frames=frames(), registry=reg,
                                            expected_registry_head=reg.head())
        self.assertEqual(reg.status(identity)["binding"]["local_head"], head)

    def test_legacy_journal_format_is_never_adopted(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        legacy = Path(tmp.name) / "root" / f"search-{POP}"
        legacy.mkdir(parents=True)
        (legacy / "journal.jsonl").write_bytes(b"{}\n")
        reg = PodDisclosureRegistry(self.catalog())
        with self.assertRaises(DisclosureError):  # v1 leftovers are not migrated
            PodDisclosureJournal.initialize(legacy.parent, split="search",
                                            population=POP, frames=frames(),
                                            registry=reg,
                                            expected_registry_head=reg.head())
        with self.assertRaises(DisclosureError):
            PodDisclosureJournal.open(legacy.parent, split="search", population=POP)
        self.assertEqual(reg.head(), genesis_receipt())

    # -- history support is rechecked over all past decisions -----------------
    def test_history_recheck_blocks_forged_incompatible_history(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        head = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])["head_after"]
        receipt = reg.head()  # a valid current receipt: the CAS cannot be the cause
        db = root / f"search-{POP}" / "journal.db"

        def forge(values):
            """Append a chain-consistent batch releasing E with these values."""
            sha = sha256(values_bytes(values)).hexdigest()
            name = f"E-{pin('E')}-{sha}.jsonl"
            (root / f"search-{POP}" / "profiles" / name).write_bytes(
                values_bytes(values))
            core = {"type": "batch", "schema": SCHEMA, "split": "search",
                    "population": POP, "batch": 1, "previous": head,
                    "cohort_sha256": info["cohort_sha256"],
                    "released": {"E": {"profile": pin("E"), "file": name,
                                       "values_sha256": sha}}}
            forged_head = digest(core)
            with raw_db(db) as raw:
                raw.execute("INSERT INTO records VALUES(2,?)",
                            (json.dumps(dict(core, head=forged_head),
                                        sort_keys=True, separators=(",", ":")),))
                raw.execute("INSERT INTO reservations VALUES(2,?,?,?)",
                            (pin("forged"), 99, pin("receipt")))
            return forged_head

        def unforge():
            with raw_db(db) as raw:
                raw.execute("DELETE FROM reservations WHERE seq=2")
                raw.execute("DELETE FROM records WHERE seq=2")

        for label, values in (("four-groups", [VA] * 7 + [VE] * 4),
                              ("identical", [VA] * 11)):
            with self.subTest(label=label):
                forged_head = forge(values)
                try:
                    # The refusal is the history's support, not a CAS: the
                    # receipt is the verified current head, everything else
                    # in the forged record is chain-consistent. Even
                    # head_state refuses the forged history now.
                    with self.assertRaises(DisclosureError):
                        self.call(journal, reg, forged_head,
                                  [cand("C", [VB] * 11)], receipt=receipt)
                    with self.assertRaises(DisclosureError):
                        self.state(root)
                    with raw_db(db) as raw:
                        text = raw.execute(
                            "SELECT record FROM records WHERE seq=2").fetchone()[0]
                    self.assertEqual(json.loads(text)["head"], forged_head)
                    self.assertIsNone(raw_db_rows(db, 3))  # nothing appended
                finally:
                    unforge()
        # Control: the identical call succeeds with the same receipt once
        # the forged batch is gone.
        control = self.call(journal, reg, head, [cand("C", [VB] * 11)],
                            receipt=receipt)
        self.assertEqual(control["allowed"], ["C"])
        self.assertEqual(control["registry_receipt"], reg.head())
    # -- fixation failure: window C, reconcile by the saved receipt -----------
    def test_fixation_failure_recovered_by_saved_receipt(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)

        class NoCommitRegistry(PodDisclosureRegistry):
            def commit(self, *args, **kwargs):
                raise RegistryError()

        failing = NoCommitRegistry(reg._catalog)
        with self.assertRaises(DisclosureUncertain) as caught:
            self.call(journal, failing, info["head"], [cand("A", [VA] * 11)])
        # Exact uncertain shape: applied, no receipt, the reservation pin.
        self.assertTrue(caught.exception.applied)
        self.assertIsNone(caught.exception.registry_receipt)
        self.assertEqual(caught.exception.local_head_after,
                         self.state(root)["local_head"])
        # The local record is durably applied; the registry stays pending.
        state = self.state(root)
        self.assertEqual(state["local_seq"], 1)
        status = reg.status(identity)
        self.assertEqual(status["binding"]["local_head"], info["head"])
        pending = status["pending"]
        self.assertIsNotNone(pending)
        self.assertEqual(caught.exception.reservation_id,
                         pending["reservation_id"])
        self.assertEqual((state["registry_seq"], state["registry_head_sha256"]),
                         (pending["reservation_receipt"]["seq"],
                          pending["reservation_receipt"]["head_sha256"]))
        unchanged = self.state(root)
        for given in (None, genesis_receipt()):
            report = reg.reconcile(identity, journal.head_state(),
                                   expected_registry_head=given)
            self.assertEqual(report["reconcile_status"], "blocked_receipt_mismatch")
            self.assertIsNotNone(reg.status(identity)["pending"])
        stale = self.open_journal(root).head_state()
        stale["local_head"], stale["local_seq"] = info["head"], 0  # old snapshot
        report = reg.reconcile(identity, stale, expected_registry_head=genesis_receipt())
        self.assertEqual(report["reconcile_status"], "pending_unapplied")
        self.assertIsNotNone(reg.status(identity)["pending"])  # never dropped
        report = reg.reconcile(identity, self.state(root),
                               expected_registry_head=pending["reservation_receipt"])
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        self.assertEqual(reg.status(identity)["binding"]["local_head"],
                         state["local_head"])
        self.assertIsNone(reg.status(identity)["pending"])
        with self.assertRaises(DisclosureError):  # stale head after the window
            self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        again = self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)])
        self.assertTrue(again["suppressed"])  # already applied, only reported
        self.assertEqual(again["previously_released"], ["A"])
        self.assertEqual(self.state(root), unchanged)

    # -- fixation failure before the local append: window B -------------------
    def test_reserve_window_continues_same_pending(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)

        def boom(*args, **kwargs):
            raise RuntimeError("apply-marker")

        journal._apply = boom  # reserve succeeds, local append never lands
        with self.assertRaises(DisclosureError) as failure:
            self.call(journal, reg, info["head"], [cand("C", [VB] * 6 + [VA] * 5)])
        self.assertNotIn("apply-marker", str(failure.exception))
        self.assertEqual(self.state(root)["local_seq"], 0)
        pending = reg.status(identity)["pending"]
        self.assertIsNotNone(pending)
        receipt = pending["reservation_receipt"]
        # A different planned transition is blocked while this pending exists.
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, info["head"], [cand("E", [VA] * 5 + [VC] * 6)])
        self.assertEqual(reg.status(identity)["pending"]["reservation_id"],
                         pending["reservation_id"])
        self.assertEqual(self.state(root)["local_seq"], 0)
        # A stale registry receipt cannot continue the reservation either.
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, info["head"], [cand("C", [VB] * 6 + [VA] * 5)],
                      receipt=genesis_receipt())
        self.assertIsNotNone(reg.status(identity)["pending"])
        # The same transition with a fresh receipt continues the SAME pending
        # and finishes it; the journal stores exactly that reservation's receipt.
        recovered = self.open_journal(root)
        decision = self.call(recovered, reg, info["head"],
                             [cand("C", [VB] * 6 + [VA] * 5)])
        self.assertEqual(decision["allowed"], ["C"])
        state = self.state(root)
        self.assertEqual(state["local_seq"], 1)
        self.assertEqual((state["registry_seq"], state["registry_head_sha256"]),
                         (receipt["seq"], receipt["head_sha256"]))
        self.assertEqual(reg.status(identity)["binding"]["local_head"],
                         state["local_head"])
        self.assertIsNone(reg.status(identity)["pending"])

    # -- negative race: recovery vs a different write -------------------------
    def test_recovery_write_race_exactly_one_wins(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        journal._apply = boom
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, info["head"], [cand("C", [VB] * 6 + [VA] * 5)])
        del journal._apply
        pending = reg.status(identity)["pending"]
        receipt, head = reg.head(), info["head"]
        barrier = threading.Barrier(2)
        outcomes, lock = [], threading.Lock()

        def runner(values):
            barrier.wait()
            try:
                decision = self.call(journal, reg, head, values, receipt=receipt)
                with lock:
                    outcomes.append(("ok", decision))
            except DisclosureError:
                with lock:
                    outcomes.append(("error", None))

        threads = [threading.Thread(target=runner, args=(candidates,))
                   for candidates in ([cand("C", [VB] * 6 + [VA] * 5)],  # same pending
                                      [cand("E", [VA] * 5 + [VC] * 6)])]  # other write
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(kind for kind, _ in outcomes), ["error", "ok"])
        decision = next(d for kind, d in outcomes if kind == "ok")
        self.assertEqual(decision["allowed"], ["C"])  # the same pending won
        self.assertEqual(self.state(root)["local_seq"], 1)
        self.assertEqual(reg.status(identity)["binding"]["local_head"],
                         decision["head_after"])
        report = reg.reconcile(identity, self.state(root),
                               expected_registry_head=None)
        self.assertEqual(report["reconcile_status"], "consistent")
        loser = self.call(journal, reg, decision["head_after"],
                          [cand("E", [VA] * 5 + [VC] * 6)])
        self.assertTrue(loser["suppressed"])  # joint pattern in one group

    # -- lost reserve reply, catalog advanced elsewhere, then recovery --------
    def test_lost_reply_then_other_identity_advances_catalog(self):
        root_a, reg, info_a = self.journal()
        identity_a = info_a["identity_id"]
        journal_a = self.open_journal(root_a)

        def boom(*args, **kwargs):
            raise RuntimeError("lost reply")

        journal_a._apply = boom
        with self.assertRaises(DisclosureError):
            self.call(journal_a, reg, info_a["head"], [cand("C", [VB] * 11)])
        del journal_a._apply
        bound = reg.status(identity_a)["pending"]["reservation_receipt"]
        # Another history under the same catalog advances the global head.
        root_b, _, info_b = self.journal(count=12, split="holdout", reg=reg,
                                         prefix="h")
        decision_b = self.call(self.open_journal(root_b, split="holdout"), reg,
                               info_b["head"], [cand("A", [VD] * 12)])
        self.assertEqual(decision_b["allowed"], ["A"])
        self.assertGreater(reg.head()["seq"], bound["seq"])
        self.assertEqual(reg.status(identity_a)["pending"]["reservation_receipt"],
                         bound)  # immutable receipt recovered from the chain
        # The lost reply is repaired by repeating the same transition.
        decision_a = self.call(self.open_journal(root_a), reg, info_a["head"],
                               [cand("C", [VB] * 11)])
        self.assertEqual(decision_a["allowed"], ["C"])
        state = self.state(root_a)
        self.assertEqual((state["registry_seq"], state["registry_head_sha256"]),
                         (bound["seq"], bound["head_sha256"]))
        report = reg.reconcile(identity_a, state, expected_registry_head=None)
        self.assertEqual(report["reconcile_status"], "consistent")
        self.assertEqual(self.state(root_b, split="holdout")["local_seq"], 1)

    # -- contract version guard ------------------------------------------------
    def test_contract_version_guard(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        db = root / f"search-{POP}" / "journal.db"

        class BadViewRegistry(PodDisclosureRegistry):
            def reserve(self, *args, **kwargs):
                view = PodDisclosureRegistry.reserve(self, *args, **kwargs)
                return {key: value for key, value in view.items()
                        if key != "reservation_receipt"}

        with self.assertRaises(DisclosureError):  # foreign view shape refused
            self.call(journal, BadViewRegistry(reg._catalog), info["head"],
                      [cand("A", [VA] * 11)])
        self.assertEqual(self.state(root)["local_seq"], 0)
        pending = reg.status(info["identity_id"])["pending"]
        self.assertIsNotNone(pending)  # the reserved transition is intact
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        self.assertEqual(decision["allowed"], ["A"])  # continued by the real one
        self.assertEqual((self.state(root)["registry_seq"],
                          self.state(root)["registry_head_sha256"]),
                         (pending["reservation_receipt"]["seq"],
                          pending["reservation_receipt"]["head_sha256"]))
        with raw_db(db) as raw:
            raw.execute("UPDATE meta SET value='pod-disclosure-registry-v99'"
                        " WHERE key='registry_schema'")
        with self.assertRaises(DisclosureError):  # incompatible contract
            self.call(journal, reg, decision["head_after"], [cand("C", [VB] * 11)])
        with self.assertRaises(DisclosureError):  # even reads refuse
            self.state(root)

    # -- no-op confirms the expected external head -----------------------------
    def test_noop_verifies_expected_external_head(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        stale = reg.head()  # captured before the batch
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        self.assertEqual(decision["registry_receipt"], reg.head())
        with self.assertRaises(DisclosureError):  # stale head on a no-op
            self.call(journal, reg, decision["head_after"],
                      [cand("A", [VA] * 11)], receipt=stale)
        self.assertEqual(self.state(root)["local_seq"], 1)  # nothing changed
        noop = self.call(journal, reg, decision["head_after"],
                         [cand("A", [VA] * 11)])
        self.assertTrue(noop["suppressed"])
        self.assertEqual(noop["registry_receipt"], reg.head())

    # -- agreed authorize_db seam ----------------------------------------------
    def test_authorize_db_gate(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        seen = []

        def allow(db):
            seen.append(db)  # the catalog connection inside the registry tx
            return True

        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)],
                             authorize_db=allow)
        self.assertEqual(decision["allowed"], ["A"])
        self.assertEqual(decision["registry_receipt"], reg.head())
        self.assertTrue(seen)
        self.assertTrue(all(isinstance(db, sqlite3.Connection) for db in seen))
        seen.clear()
        noop = self.call(journal, reg, decision["head_after"],
                         [cand("A", [VA] * 11)], authorize_db=allow)
        self.assertTrue(noop["suppressed"])  # the no-op check runs the same gate
        self.assertEqual(noop["registry_receipt"], reg.head())
        self.assertTrue(seen)
        with self.assertRaises(DisclosureError):  # not callable
            self.call(journal, reg, decision["head_after"],
                      [cand("A", [VA] * 11)], authorize_db=42)

    def test_authorize_db_refusals(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        # A real allowed publication first: the no-op below is genuine.
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        self.assertEqual(decision["allowed"], ["A"])
        # Spy on the agreed no-op seam.
        confirm_calls, real_confirm = [], reg.confirm_bound

        def spy_confirm(*args, **kwargs):
            confirm_calls.append("confirm_bound")
            return real_confirm(*args, **kwargs)

        reg.confirm_bound = spy_confirm
        self.addCleanup(lambda: delattr(reg, "confirm_bound"))

        def deny(db):
            return 1  # truthy but not exactly True

        def explode(db):
            raise ValueError("gate-marker")

        for gate in (deny, explode):
            with self.subTest(gate=gate.__name__):
                # A new candidate goes through reserve, whose gate denies
                # before confirm_bound is ever reached.
                confirm_calls.clear()
                with self.assertRaises(DisclosureError) as caught:
                    self.call(journal, reg, decision["head_after"],
                              [cand("C", [VB] * 11)], authorize_db=gate)
                self.assertNotIsInstance(caught.exception, DisclosureUncertain)
                self.assertNotIn("gate-marker", str(caught.exception))
                self.assertEqual(confirm_calls, [])
                confirm_calls.clear()
                with self.subTest(noop=gate.__name__):
                    # A genuine no-op of the released code: the refusal
                    # provably happens inside confirm_bound.
                    with self.assertRaises(DisclosureError):
                        self.call(journal, reg, decision["head_after"],
                                  [cand("A", [VA] * 11)], authorize_db=gate)
                    self.assertEqual(confirm_calls, ["confirm_bound"])
        self.assertEqual(self.state(root)["local_seq"], 1)  # nothing applied
        # The aborted candidate leaves no published file behind; the
        # allowed one stays.
        self.assertEqual(list((root / f"search-{POP}" / "profiles").glob("C-*.jsonl")),
                         [])
        self.assertTrue(list((root / f"search-{POP}" / "profiles").glob("A-*.jsonl")))

    # -- rollback of the catalog with a surviving external head ----------------
    def test_rollback_with_surviving_external_head(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        surviving = reg.head()  # the operator's external receipt
        catalog = reg._catalog
        with catalog.open(True) as db:
            for table in ("pod_disclosure_registry_reservations",
                          "pod_disclosure_registry_bindings",
                          "pod_disclosure_registry_aliases",
                          "pod_disclosure_registry_identities",
                          "pod_disclosure_registry_membership",
                          "pod_disclosure_registry_entries",
                          "pod_disclosure_registry_head"):
                db.execute(f"DROP TABLE {table}")
        rolled = PodDisclosureRegistry(catalog)  # empty genesis again
        self.assertEqual(rolled.head(), genesis_receipt())
        with self.assertRaises(DisclosureError):  # CAS refuses the survivor
            self.call(self.open_journal(root), rolled, decision["head_after"],
                      [cand("C", [VB] * 11)], receipt=surviving)
        self.assertEqual(self.state(root)["local_seq"], 1)  # nothing applied
        with self.assertRaises(DisclosureError):  # completion refuses pre-write
            PodDisclosureJournal.initialize(root, split="search", population=POP,
                                            frames=frames(), registry=rolled,
                                            expected_registry_head=surviving)
        with self.assertRaises(DisclosureError):  # fresh genesis refuses too
            PodDisclosureJournal.initialize(root.parent / "root2", split="search",
                                            population=POP, frames=frames(),
                                            registry=rolled,
                                            expected_registry_head=surviving)
        self.assertFalse((root.parent / "root2").exists())
        # The rolled-back catalog does not even know the identity: reconcile
        # refuses outright and resolves nothing.
        with self.assertRaises(RegistryError):
            rolled.reconcile(identity, self.state(root), expected_registry_head=None)

    # -- a values file vanishing between commit and confirmation ---------------
    def test_file_vanishing_between_local_and_registry_commit(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        name = f"A-{pin('A')}-{sha256(values_bytes([VA] * 11)).hexdigest()}.jsonl"
        target = root / f"search-{POP}" / "profiles" / name

        def vanishing_commit(*args, **kwargs):
            target.unlink()  # lost between the local and registry commits
            raise RegistryError()

        reg.commit = vanishing_commit
        self.addCleanup(lambda: delattr(reg, "commit"))
        with self.assertRaises(DisclosureUncertain):
            self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        with self.assertRaises(DisclosureError):  # no verified state for reconcile
            self.state(root)
        self.assertIsNotNone(reg.status(identity)["pending"])
        target.write_bytes(values_bytes([VA] * 11))  # operator restores the file
        state = self.state(root)
        report = reg.reconcile(identity, state, expected_registry_head=reg.status(
            identity)["pending"]["reservation_receipt"])
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        again = self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)])
        self.assertTrue(again["suppressed"])
        self.assertEqual(again["previously_released"], ["A"])
        self.assertEqual(again["registry_receipt"], reg.head())

    def test_confirmed_commit_with_lost_file_still_blocks_reads(self):
        root, reg, info = self.journal()
        journal = self.open_journal(root)
        name = f"A-{pin('A')}-{sha256(values_bytes([VA] * 11)).hexdigest()}.jsonl"
        target = root / f"search-{POP}" / "profiles" / name
        real_commit = reg.commit

        def vanishing_commit(*args, **kwargs):
            target.unlink()  # lost, yet the registry commit still lands
            return real_commit(*args, **kwargs)

        reg.commit = vanishing_commit
        self.addCleanup(lambda: delattr(reg, "commit"))
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        self.assertEqual(decision["allowed"], ["A"])  # the transition is confirmed
        with self.assertRaises(DisclosureError):  # but reads refuse the lost file
            self.state(root)
        target.write_bytes(values_bytes([VA] * 11))
        report = reg.reconcile(info["identity_id"], self.state(root),
                               expected_registry_head=None)
        self.assertEqual(report["reconcile_status"], "consistent")

    # -- a commit racing an independent campaign is uncertain ------------------
    def test_commit_race_with_independent_campaign_is_uncertain(self):
        root_a, reg, info_a = self.journal()
        identity_a = info_a["identity_id"]
        journal_a = self.open_journal(root_a)
        root_b, _, info_b = self.journal(count=12, split="holdout", reg=reg,
                                         prefix="h")
        journal_b = self.open_journal(root_b, split="holdout")
        real_commit = reg.commit
        intercept = {"once": True}

        def racing_commit(*args, **kwargs):
            if intercept.pop("once", False):  # intercept A's first commit only
                decision_b = journal_b.disclose(reg, [cand("A", [VD] * 12)],
                                                expected_head_sha256=info_b["head"],
                                                expected_registry_head=reg.head())
                self.assertEqual(decision_b["allowed"], ["A"])
            return real_commit(*args, **kwargs)

        reg.commit = racing_commit
        self.addCleanup(lambda: delattr(reg, "commit"))
        with self.assertRaises(DisclosureUncertain) as caught:
            self.call(journal_a, reg, info_a["head"],
                      [cand("C", [VB] * 6 + [VA] * 5)])
        # B completed fully through the same (now disarmed) commit: the
        # committed binding matches its journal and no pending remains.
        state_b = self.state(root_b, split="holdout")
        self.assertEqual(state_b["local_seq"], 1)
        status_b = reg.status(info_b["identity_id"])
        self.assertEqual(status_b["binding"]["local_head"], state_b["local_head"])
        self.assertIsNone(status_b["pending"])
        self.assertTrue(caught.exception.applied)  # A: durable, unconfirmed
        self.assertIsNone(caught.exception.registry_receipt)
        state_a = self.state(root_a)
        self.assertEqual(state_a["local_seq"], 1)
        pending = reg.status(identity_a)["pending"]
        self.assertIsNotNone(pending)
        self.assertEqual(caught.exception.reservation_id,
                         pending["reservation_id"])
        report = reg.reconcile(identity_a, state_a, expected_registry_head=reg.status(
            identity_a)["pending"]["reservation_receipt"])
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        again = self.call(journal_a, reg, state_a["local_head"],
                          [cand("C", [VB] * 6 + [VA] * 5)])
        self.assertTrue(again["suppressed"])  # no-op confirmation of the batch
        self.assertEqual(again["previously_released"], ["C"])
        self.assertEqual(again["registry_receipt"], reg.head())

    # -- losing initializer never deletes foreign state ------------------------
    def test_losing_initializer_never_deletes_foreign_state(self):
        reg = PodDisclosureRegistry(self.catalog())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "root"
        barrier = threading.Barrier(2)
        outcomes, lock = [], threading.Lock()

        def starter(prefix):
            barrier.wait()
            try:
                info = PodDisclosureJournal.initialize(
                    root, split="search", population=POP,
                    frames=frames(prefix=prefix), registry=reg,
                    expected_registry_head=reg.head())
                with lock:
                    outcomes.append(("ok", info))
            except DisclosureError:
                with lock:
                    outcomes.append(("error", None))

        threads = [threading.Thread(target=starter, args=(prefix,))
                   for prefix in ("f", "h")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(kind for kind, _ in outcomes), ["error", "ok"])
        winner = next(info for kind, info in outcomes if kind == "ok")
        # The winner's composition, files and binding are intact.
        self.assertIn(winner["identity_id"],
                      (composition_pin(frames()), composition_pin(frames(prefix="h"))))
        self.assertEqual(self.state(root)["local_seq"], 0)
        self.assertTrue((root / f"search-{POP}" / "journal.db").is_file())
        self.assertTrue((root / f"search-{POP}" / "cohort.jsonl").is_file())
        winner_journal = self.open_journal(root)
        decision = self.call(winner_journal, reg, winner["head"],
                             [cand("A", [VD] * 11)])
        self.assertEqual(decision["allowed"], ["A"])
        # Foreign leftovers are refused, never deleted.
        foreign = root / "holdout-x" / f"search-{POP}"
        foreign.mkdir(parents=True)
        foreign_db = foreign / "journal.db"
        foreign_db.write_bytes(b"foreign-bytes")
        with self.assertRaises(DisclosureError):
            PodDisclosureJournal.initialize(foreign.parent, split="search",
                                            population=POP, frames=frames(5),
                                            registry=reg,
                                            expected_registry_head=reg.head())
        self.assertEqual(foreign_db.read_bytes(), b"foreign-bytes")
        (foreign / "cohort.jsonl").write_bytes(b"foreign-cohort")
        with self.assertRaises(DisclosureError):
            PodDisclosureJournal.initialize(foreign.parent, split="search",
                                            population=POP, frames=frames(5),
                                            registry=reg,
                                            expected_registry_head=reg.head())
        self.assertEqual((foreign / "cohort.jsonl").read_bytes(), b"foreign-cohort")

    # -- local COMMIT exception: unknown outcome, files kept -------------------
    def test_local_commit_exception_keeps_files_and_is_uncertain(self):
        for variant in ("before", "after"):
            with self.subTest(variant=variant):
                root, reg, info = self.journal()
                identity = info["identity_id"]
                journal = self.open_journal(root)
                real_connect = pod_disclosures.sqlite3.connect

                class FlakyConnection:
                    def __init__(self, inner):
                        self._inner = inner
                        self._armed = True

                    def execute(self, sql, *args):
                        if sql == "COMMIT" and self._armed:
                            self._armed = False
                            if variant == "after":
                                self._inner.execute(sql, *args)  # lands
                                raise sqlite3.OperationalError("after-commit fault")
                            raise sqlite3.OperationalError("pre-commit fault")
                        return self._inner.execute(sql, *args)

                    def close(self):
                        return self._inner.close()

                    def __getattr__(self, name):
                        return getattr(self._inner, name)

                def flaky_connect(path, *args, **kwargs):
                    conn = real_connect(path, *args, **kwargs)
                    if os.fspath(path).endswith("journal.db"):
                        return FlakyConnection(conn)
                    return conn

                with mock.patch.object(pod_disclosures.sqlite3, "connect",
                                       flaky_connect):
                    with self.assertRaises(DisclosureUncertain) as caught:
                        self.call(journal, reg, info["head"],
                                  [cand("A", [VA] * 11)])
                self.assertIsNone(caught.exception.applied)  # unknown, not claimed
                self.assertIsNone(caught.exception.registry_receipt)
                # Files were kept: the moved values file exists either way.
                name = f"A-{pin('A')}-{sha256(values_bytes([VA] * 11)).hexdigest()}.jsonl"
                self.assertTrue((root / f"search-{POP}" / "profiles" / name).is_file())
                # A real verified read resolves the local truth, asserted by
                # variant name, not by observation.
                state = self.state(root)
                pending = reg.status(identity)["pending"]
                self.assertIsNotNone(pending)
                self.assertEqual(caught.exception.reservation_id,
                                 pending["reservation_id"])
                self.assertEqual(state["local_seq"], 0 if variant == "before" else 1)
                if variant == "after":  # the commit had landed
                    self.assertEqual(state["local_head"],
                                     caught.exception.local_head_after)
                    report = reg.reconcile(identity, state, expected_registry_head=reg.status(
                        identity)["pending"]["reservation_receipt"])
                    self.assertEqual(report["reconcile_status"],
                                     "committed_by_reconcile")
                    again = self.call(journal, reg, state["local_head"],
                                      [cand("A", [VA] * 11)])
                    self.assertTrue(again["suppressed"])
                    self.assertEqual(again["previously_released"], ["A"])
                    self.assertEqual(again["registry_receipt"], reg.head())
                else:  # "before": the commit never landed
                    # The same pending is continued with the same transition.
                    retry = self.call(self.open_journal(root), reg,
                                      state["local_head"], [cand("A", [VA] * 11)])
                    self.assertEqual(retry["allowed"], ["A"])
                    self.assertEqual(retry["registry_receipt"], reg.head())
                    self.assertIsNone(reg.status(identity)["pending"])
                self.assertEqual((self.state(root)["local_seq"],
                                  reg.status(identity)["binding"]["local_head"]),
                                 (1, self.state(root)["local_head"]))

    # -- SQLite auto-rollback: files are kept for the next writer --------------
    def test_auto_rollback_keeps_files_for_next_writer(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        planned_bytes = values_bytes([VA] * 11)
        name = f"A-{pin('A')}-{sha256(planned_bytes).hexdigest()}.jsonl"
        target = root / f"search-{POP}" / "profiles" / name

        def failing_apply(conn, planned, reservation):
            conn.execute("INSERT INTO reservations VALUES(?,?,?,?)",
                         (planned["seq"], reservation["reservation_id"], 0,
                          pin("seed")))
            try:
                # A duplicate with ROLLBACK semantics: SQLite itself ends
                # the transaction and releases the write lock before the
                # error reaches the journal's handler.
                conn.execute("INSERT OR ROLLBACK INTO reservations"
                             " VALUES(?,?,?,?)",
                             (planned["seq"], reservation["reservation_id"],
                              0, pin("seed")))
            except sqlite3.IntegrityError:
                # The lock is already released: another writer continues
                # the same pending right now, absorbs the moved values
                # file and commits a record that references it.
                decision_b = self.call(self.open_journal(root), reg,
                                       info["head"], [cand("A", [VA] * 11)])
                self.assertEqual(decision_b["allowed"], ["A"])
                self.assertEqual(reg.status(identity)["binding"]["local_head"],
                                 decision_b["head_after"])
                raise  # A's handler must now run _abort with the lock gone

        journal._apply = failing_apply
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        del journal._apply
        # No published values were deleted without a proven lock: the file
        # referenced by the other writer's committed record still exists.
        self.assertTrue(target.is_file())
        # Its files and head are readable and fully verified.
        state = self.state(root)
        self.assertEqual(state["local_seq"], 1)
        self.assertEqual(reg.status(identity)["binding"]["local_head"],
                         state["local_head"])
        self.assertIsNone(reg.status(identity)["pending"])
        noop = self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)])
        self.assertTrue(noop["suppressed"])
        self.assertEqual(noop["previously_released"], ["A"])
        self.assertEqual(noop["registry_receipt"], reg.head())

    # -- a failed cohort write never blocks re-initialization ------------------
    def test_failed_cohort_write_does_not_block_reinitialization(self):
        reg = PodDisclosureRegistry(self.catalog())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "root"
        foreign = root / "unrelated"
        foreign.mkdir(parents=True)
        (foreign / "keep.txt").write_bytes(b"foreign")
        with mock.patch.object(pod_disclosures.os, "fsync",
                               side_effect=OSError("disk full")):
            with self.assertRaises(DisclosureError):
                PodDisclosureJournal.initialize(
                    root, split="search", population=POP, frames=frames(),
                    registry=reg, expected_registry_head=reg.head())
        # Own paths are fully cleaned (the spool tmp was registered in
        # created right after its exclusive open); foreign paths survive.
        self.assertFalse((root / f"search-{POP}").exists())
        self.assertEqual((foreign / "keep.txt").read_bytes(), b"foreign")
        self.assertEqual(reg.head(), genesis_receipt())  # registry untouched
        # Re-initialization is not blocked by the failed write/fsync.
        info = PodDisclosureJournal.initialize(
            root, split="search", population=POP, frames=frames(),
            registry=reg, expected_registry_head=reg.head())
        decision = self.call(self.open_journal(root), reg, info["head"],
                             [cand("A", [VA] * 11)])
        self.assertEqual(decision["allowed"], ["A"])

    # -- no-op is blocked before reconcile and allowed after -------------------
    def test_noop_blocked_before_reconcile_then_allowed(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        decision = self.call(journal, reg, info["head"], [cand("A", [VA] * 11)])
        # A pending reservation appears (reserve done, journal not applied).
        def boom(*args, **kwargs):
            raise RuntimeError("apply-marker")

        journal._apply = boom
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, decision["head_after"],
                      [cand("C", [VB] * 6 + [VA] * 5)])
        del journal._apply
        # The no-op refuses before reconcile: it actually goes through
        # confirm_bound (the gate runs inside its transaction) and the
        # refusal is the pending reservation, with the binding still at
        # the old seq.
        calls = []

        def gate(db):
            calls.append("gate")
            return True

        before = reg.head()  # the pre-recovery (old) global head
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, decision["head_after"],
                      [cand("A", [VA] * 11)], authorize_db=gate)
        self.assertEqual(calls, ["gate"])
        self.assertEqual(reg.status(identity)["binding"]["local_seq"], 1)
        self.assertIsNotNone(reg.status(identity)["pending"])
        # The same pending is continued to a confirmed commit.
        recovered = self.call(self.open_journal(root), reg, decision["head_after"],
                              [cand("C", [VB] * 6 + [VA] * 5)])
        self.assertEqual(recovered["allowed"], ["C"])
        self.assertIsNone(reg.status(identity)["pending"])
        # Now the no-op succeeds with the exact NEW receipt: after -> the
        # binding and the confirmed receipt carry the new seq.
        noop = self.call(journal, reg, recovered["head_after"],
                         [cand("A", [VA] * 11)])
        self.assertTrue(noop["suppressed"])
        self.assertEqual(noop["previously_released"], ["A"])
        self.assertEqual(noop["registry_receipt"], reg.head())
        self.assertGreater(noop["registry_receipt"]["seq"], before["seq"])
        self.assertEqual(reg.status(identity)["binding"]["local_seq"], 2)

    # -- a real revocation between reserve and commit --------------------------
    def test_revoked_commit_between_reserve_and_commit(self):
        root, reg, info = self.journal()
        identity = info["identity_id"]
        journal = self.open_journal(root)
        gate_calls, confirm_calls = [], []
        real_confirm = reg.confirm_bound

        def spy_confirm(*args, **kwargs):
            confirm_calls.append("confirm_bound")
            return real_confirm(*args, **kwargs)

        reg.confirm_bound = spy_confirm
        self.addCleanup(lambda: delattr(reg, "confirm_bound"))

        def revoking_gate(db):
            gate_calls.append(True)
            return len(gate_calls) < 2  # admit the reserve, revoke the commit

        with self.assertRaises(DisclosureUncertain) as caught:
            self.call(journal, reg, info["head"], [cand("A", [VA] * 11)],
                      authorize_db=revoking_gate)
        self.assertTrue(caught.exception.applied)  # the local batch is durable
        self.assertIsNone(caught.exception.registry_receipt)
        state = self.state(root)
        self.assertEqual(state["local_seq"], 1)
        pending = reg.status(identity)["pending"]
        self.assertIsNotNone(pending)
        self.assertEqual(gate_calls, [True, True])  # reserve, revoked commit
        self.assertEqual(confirm_calls, [])  # confirm_bound was not reached yet
        # No-op refuses before reconcile: the refusal provably happens
        # inside confirm_bound (the spy runs) with the still-revoking gate,
        # the binding is still at the old seq and nothing moves.
        before = reg.head()
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)],
                      authorize_db=revoking_gate)
        self.assertEqual(confirm_calls, ["confirm_bound"])
        self.assertEqual(gate_calls, [True, True, True])  # revoked a third time
        self.assertEqual(reg.status(identity)["binding"]["local_seq"], 0)
        self.assertIsNotNone(reg.status(identity)["pending"])
        self.assertEqual(self.state(root)["local_seq"], 1)  # journal unchanged
        # Recovery with the real head_state and the external receipt.
        report = reg.reconcile(identity, state, expected_registry_head=reg.status(
            identity)["pending"]["reservation_receipt"])
        self.assertEqual(report["reconcile_status"], "committed_by_reconcile")
        # Even after reconcile, a still-revoking gate refuses the same
        # candidate inside confirm_bound: the binding is already at the
        # new seq, no pending, and both heads stay untouched.
        heads = (reg.head(), self.state(root)["local_head"])
        with self.assertRaises(DisclosureError):
            self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)],
                      authorize_db=revoking_gate)
        self.assertEqual(confirm_calls, ["confirm_bound", "confirm_bound"])
        self.assertEqual(len(gate_calls), 4)  # admitted, revoked, revoked twice
        status = reg.status(identity)
        self.assertEqual(status["binding"]["local_seq"], 1)  # confirmed new seq
        self.assertIsNone(status["pending"])
        self.assertEqual(reg.head(), heads[0])  # registry head unmoved
        self.assertEqual(self.state(root)["local_head"], heads[1])  # journal unmoved
        # The same candidate with an explicitly granting callback is allowed.
        def granting_gate(db):
            gate_calls.append(True)
            return True

        noop = self.call(journal, reg, state["local_head"], [cand("A", [VA] * 11)],
                         authorize_db=granting_gate)
        self.assertTrue(noop["suppressed"])
        self.assertEqual(noop["previously_released"], ["A"])
        self.assertEqual(noop["registry_receipt"], reg.head())
        self.assertGreater(noop["registry_receipt"]["seq"], before["seq"])
        self.assertEqual(reg.status(identity)["binding"]["local_seq"], 1)  # new
        self.assertEqual(len(confirm_calls), 3)  # refused twice, then confirmed

    # -- parity with the old cohort scorer -------------------------------------
    def test_old_scorer_joint_pattern_parity(self):
        label_frames, labels = {}, {}
        for i in range(11):
            key = f"s{i:02d}"
            label_frames[key] = dict(image_sha256=pin(key), label_sha256=pin("x"),
                                     group=f"g{i}", size="small")
            labels[key] = dict(general=["x"])

        def result(preds):
            frames_out = {}
            for (key, row), tags in zip(label_frames.items(), preds, strict=True):
                frames_out[key] = dict(complete=True, image_sha256=row["image_sha256"],
                                       merged_tags=dict(general=list(tags)))
            return dict(complete=True, mode="reuse_only",
                        model_calls=dict.fromkeys(CALLS, 0), cost_us=1,
                        profile_sha256=pin("A"), frames=frames_out)

        manifest = dict(schema="cohort-score-v1", part="search", frames=label_frames,
                        profiles={"A": pin("A"), "C": pin("C")},
                        vocabulary_sha256=sha256(VOCAB).hexdigest())
        results = {}
        for name, preds in (("A", [["x"]] * 11), ("C", [["y"]] * 6 + [["x"]] * 5)):
            results[name] = result(preds)
            results[name]["profile_sha256"] = pin(name)

        def project_with(results, ledger):
            run = dict(part="search", complete=True, mode="reuse_only",
                       model_calls=dict.fromkeys(CALLS, 0), results=results,
                       manifest_sha256=old_digest(manifest))
            return project(manifest, labels, VOCAB, run,
                           manifest_sha256=old_digest(manifest),
                           run_sha256=old_digest(run), history=ledger,
                           history_sha256=old_digest(ledger))

        public, ledger = project_with(results, initial_history(population(manifest)))
        self.assertEqual(set(public["profiles"]), {"A", "C"})
        manifest["profiles"]["E"] = pin("E")
        results["E"] = result([["x"]] * 5 + [["z"]] * 6)
        results["E"]["profile_sha256"] = pin("E")
        denied, _ = project_with(results, ledger)
        self.assertEqual(denied, {"suppressed": True})

        pop = population(manifest)
        self.assertEqual(pop, population_for(manifest))
        root, reg, info = self.journal(population=pop)
        journal = self.open_journal(root, population=pop)
        head = self.call(journal, reg, info["head"], [
            cand("A", [old_digest(["x"])] * 11),
            cand("C", [old_digest(["y"])] * 6 + [old_digest(["x"])] * 5)])["head_after"]
        decision = self.call(journal, reg, head,
                             [cand("E", [old_digest(["x"])] * 5
                                    + [old_digest(["z"])] * 6)])
        self.assertTrue(decision["suppressed"])  # matches the old project outcome
        self.assertEqual(decision["head_after"], head)


if __name__ == "__main__":
    unittest.main()
